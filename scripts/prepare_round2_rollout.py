#!/usr/bin/env python
"""Select and package a verified Round-2 on-policy rollout + 24-case dev eval transfer.

Strict guarantees:
  - Train rollout set: 24 brand-new unique-prompt pairs strictly from the original
    700-pair train split, disjoint from R09's 8 train prompts/pairs and disjoint
    from all dev/test initial conditions, strictly fitting input_tokens + 2048 <= 49152.
  - Dev evaluation set: all 24 unique fitting dev prompts (representing 100% of all
    48 fitting pairs in the 100-pair dev split <= 49152), including R09's 4 dev cases
    plus 20 new unique dev cases.
  - Dev review subset: 4 new unique dev cases (2 pickup + 2 transport from dev ICs
    distinct from R09) so the Round-2 correction packet satisfies the strict
    train+dev preference_review contract (24 new train + 4 new dev = 28 items).
  - Test split is never accessed or packaged.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from typing import Any

if __name__ == "__main__":
    sys.dont_write_bytecode = True

try:
    from package_training_capacity import archive_tree, fingerprint, write_json
except ModuleNotFoundError:
    from scripts.package_training_capacity import archive_tree, fingerprint, write_json

from telemetry_reasoning.eval.review import check_sources, digest, loads
from telemetry_reasoning.models.adapters import AdapterSpec, verify_adapter
from telemetry_reasoning.models.llm import load_llm_config
from telemetry_reasoning.models.prompts import DEFAULT_TEMPLATE_DIR, TEMPLATE_FILENAMES, ModelVariant, build_prompt
from telemetry_reasoning.models.training_data import _bt_path, _split_index
from telemetry_reasoning.schemas import PairedBehaviorTree


INFERENCE_CONFIG = "configs/llm-dpo-pilot-49k-v1.yaml"
TOKENIZER_LOCK = "configs/tokenizer-llama31.json"
TASKS = ("pick_up_object", "transport_object")
CONTEXT_TOKENS = 49152
RESERVED_OUTPUT_TOKENS = 2048

# Exact 24 brand-new unique-prompt train pairs under strict <=49,152 budget.
# Combined with R09's 8 train pairs -> 32 unique train pairs:
#   early_gripper_release=7, inadequate_grip_strength=7, orientation_error=7, position_error=11
TRAIN_CELL_QUOTAS: dict[tuple[str, str], int] = {
    ("pick_up_object", "orientation_error"): 4,
    ("pick_up_object", "position_error"): 4,
    ("transport_object", "early_gripper_release"): 6,
    ("transport_object", "inadequate_grip_strength"): 6,
    ("transport_object", "position_error"): 4,
}

# 4 new unique dev review items (disjoint from R09's 4 dev items/ICs) for Round-2 packet.
DEV_REVIEW_CELL_QUOTAS: dict[tuple[str, str], int] = {
    ("pick_up_object", "orientation_error"): 1,
    ("pick_up_object", "position_error"): 1,
    ("transport_object", "early_gripper_release"): 1,
    ("transport_object", "inadequate_grip_strength"): 1,
}

REQUIRED_SOURCE = (
    INFERENCE_CONFIG,
    TOKENIZER_LOCK,
    "scripts/run_round2_rollout.sh",
    "scripts/execute_round2_rollout.py",
    "scripts/prepare_round2_rollout.py",
    "scripts/build_round2_review_packet.py",
    "scripts/package_training_capacity.py",
    "scripts/render_review_ui.py",
    "scripts/run_llm.py",
    "scripts/probe_cuda_inference.py",
)


def _relative(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if (not isinstance(name, str) or not name or path.is_absolute() or ".." in path.parts
            or "\\" in name or path.as_posix() != name or "\n" in name or "\r" in name):
        raise ValueError("unsafe relative payload path")
    return path


def _file(path: Path | str) -> Path:
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"input must be a regular, non-symlink file: {path}")
    for parent in path.parents:
        if parent.is_symlink():
            raise ValueError(f"input path contains a symlink: {path}")
    return path


def _inventory(directory: Path | str, *, exclude_top: tuple[str, ...] = ()) -> dict[str, dict[str, Any]]:
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("payload must be a real directory")
    result: dict[str, dict[str, Any]] = {}
    for path in sorted(directory.rglob("*")):
        if path.relative_to(directory).parts[0] in exclude_top:
            continue
        if path.is_symlink():
            raise ValueError("payload symlinks are prohibited")
        if path.is_file():
            result[path.relative_to(directory).as_posix()] = fingerprint(path)
    return result


def _copy(source: Path, destination: Path, originals: dict[str, dict[str, Any]] | None = None) -> None:
    source = _file(source)
    before = fingerprint(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    destination.chmod(0o755 if source.stat().st_mode & 0o111 else 0o644)
    if fingerprint(destination) != before or fingerprint(source) != before:
        raise ValueError("source changed while copying")
    if originals is not None:
        originals[str(source.resolve())] = before


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args]).decode()


def _source_names(root: Path) -> list[str]:
    tracked = set(_git(root, "ls-files", "-z").split("\0")) - {""}
    extras = set(_git(root, "ls-files", "--others", "--exclude-standard", "-z", "--",
                      "src", "scripts", "tests", "configs", "docs").split("\0")) - {""}
    names = []
    for name in sorted(tracked | extras):
        _relative(name)
        path = root / name
        if (name.startswith(("runs/", ".git/", ".venv/")) or "__pycache__" in Path(name).parts
                or path.name == ".DS_Store" or name.endswith((".pyc", ".pyo"))):
            continue
        if path.is_symlink():
            raise ValueError(f"source symlink is prohibited: {name}")
        if path.is_file():
            names.append(name)
    return names


def _write_sums(directory: Path) -> None:
    entries = _inventory(directory)
    if "SHA256SUMS" in entries:
        raise ValueError("checksum publication must be fresh")
    (directory / "SHA256SUMS").write_text(
        "".join(f"{details['sha256']}  {name}\n" for name, details in entries.items()),
        encoding="utf-8",
    )


def select_round2_cohorts(
    *,
    manifest_path: Path,
    train_budget_path: Path,
    dev_budget_path: Path,
    r09_cohort_path: Path,
    bt_dir: Path,
    bt_subdir: str = "enriched-bt",
    template_dir: Path | None = None,
    context_tokens: int = CONTEXT_TOKENS,
    reserved_output_tokens: int = RESERVED_OUTPUT_TOKENS,
    train_quotas: dict[tuple[str, str], int] | None = None,
    dev_review_quotas: dict[tuple[str, str], int] | None = None,
) -> dict[str, Any]:
    """Deterministically select 24 new unique train pairs, all 24 unique fitting dev prompts,
    and 4 new unique dev review items, auditing every BT file directly."""
    train_quotas = dict(TRAIN_CELL_QUOTAS if train_quotas is None else train_quotas)
    dev_review_quotas = dict(DEV_REVIEW_CELL_QUOTAS if dev_review_quotas is None else dev_review_quotas)

    dataset = loads(_file(manifest_path).read_bytes())
    if dataset.get("synthetic") is True or dataset.get("release_status") != "certified":
        raise ValueError("Round-2 cohort selection requires the certified non-synthetic dataset manifest")
    split_index = _split_index(dataset)

    r09_cohort = loads(_file(r09_cohort_path).read_bytes())
    if r09_cohort.get("dataset_manifest_sha256") != fingerprint(manifest_path)["sha256"]:
        raise ValueError("R09 cohort dataset manifest hash differs from supplied manifest")
    r09_keys = {(row["task"], row["pair_id"]) for row in r09_cohort["pairs"]}
    r09_train_prompts = {row["prompt_sha256"] for row in r09_cohort["pairs"] if row["split"] == "train"}
    r09_train_ics = {(row["task"], str(row["initial_condition_id"])) for row in r09_cohort["pairs"] if row["split"] == "train"}
    r09_dev_keys = {(row["task"], row["pair_id"]) for row in r09_cohort["pairs"] if row["split"] == "dev"}
    r09_dev_prompts = {row["prompt_sha256"] for row in r09_cohort["pairs"] if row["split"] == "dev"}
    r09_dev_ics = {(row["task"], str(row["initial_condition_id"])) for row in r09_cohort["pairs"] if row["split"] == "dev"}

    train_tb = loads(_file(train_budget_path).read_bytes())
    dev_tb = loads(_file(dev_budget_path).read_bytes())

    # 1. Select 24 brand-new unique-prompt train pairs strictly from the train split.
    train_candidates_by_cell: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in train_tb.get("rows", []):
        if row.get("model_variant", "main") != "main":
            continue
        key = (row["task"], row["pair_id"])
        meta = split_index.get(key)
        if meta is None or meta["split"] != "train":
            raise ValueError(f"train token budget contains non-train or unknown pair: {key}")
        if row["input_tokens"] + reserved_output_tokens > context_tokens:
            continue
        if key in r09_keys or row["prompt_sha256"] in r09_train_prompts:
            continue
        cell = (row["task"], meta["failure_mode"])
        train_candidates_by_cell.setdefault(cell, []).append({
            "task": row["task"],
            "pair_id": row["pair_id"],
            "split": "train",
            "initial_condition_id": str(meta["initial_condition_id"]),
            "failure_mode": meta["failure_mode"],
            "input_tokens": int(row["input_tokens"]),
            "prompt_sha256": row["prompt_sha256"],
        })

    selected_train: list[dict[str, Any]] = []
    used_train_prompts: set[str] = set(r09_train_prompts)
    used_train_ics_per_task: dict[str, set[str]] = {t: set() for t in TASKS}

    for cell, quota in sorted(train_quotas.items()):
        pool = list(train_candidates_by_cell.get(cell, []))
        # Deduplicate pool by prompt_sha256 keeping shortest/lowest pair_id.
        dedup: dict[str, dict[str, Any]] = {}
        for item in sorted(pool, key=lambda x: (x["input_tokens"], x["pair_id"])):
            dedup.setdefault(item["prompt_sha256"], item)
        unique_pool = list(dedup.values())
        if len(unique_pool) < quota:
            raise ValueError(f"insufficient unique fitting train prompts for {cell}: need {quota}, found {len(unique_pool)}")
        picked = 0
        while picked < quota:
            # Prefer ICs never used in R09, then ICs not yet used in this Round-2 task selection,
            # then shorter prompt, then deterministic pair_id.
            def _rank(item: dict[str, Any]) -> tuple:
                return (
                    (item["task"], item["initial_condition_id"]) in r09_train_ics,
                    item["initial_condition_id"] in used_train_ics_per_task[item["task"]],
                    item["input_tokens"],
                    item["pair_id"],
                )
            best = min(unique_pool, key=_rank)
            unique_pool.remove(best)
            if best["prompt_sha256"] in used_train_prompts:
                continue
            selected_train.append(best)
            used_train_prompts.add(best["prompt_sha256"])
            used_train_ics_per_task[best["task"]].add(best["initial_condition_id"])
            picked += 1

    # 2. Build the deduplicated unique fitting dev evaluation set (all 48 fitting dev pairs -> 24 unique prompts).
    dev_by_prompt: dict[str, list[dict[str, Any]]] = {}
    for row in dev_tb.get("rows", []):
        if row.get("model_variant", "main") != "main":
            continue
        key = (row["task"], row["pair_id"])
        meta = split_index.get(key)
        if meta is None or meta["split"] != "dev":
            raise ValueError(f"dev token budget contains non-dev or unknown pair: {key}")
        if row["input_tokens"] + reserved_output_tokens > context_tokens:
            continue
        dev_by_prompt.setdefault(row["prompt_sha256"], []).append({
            "task": row["task"],
            "pair_id": row["pair_id"],
            "split": "dev",
            "initial_condition_id": str(meta["initial_condition_id"]),
            "failure_mode": meta["failure_mode"],
            "input_tokens": int(row["input_tokens"]),
            "prompt_sha256": row["prompt_sha256"],
        })

    selected_dev: list[dict[str, Any]] = []
    dev_equivalence: list[dict[str, Any]] = []
    for sha, members in sorted(dev_by_prompt.items(), key=lambda kv: (kv[1][0]["task"], kv[1][0]["failure_mode"], int(kv[1][0]["initial_condition_id"]), kv[1][0]["pair_id"])):
        # Always preserve R09's exact dev pair_id as canonical representative when present.
        members_sorted = sorted(members, key=lambda x: ((x["task"], x["pair_id"]) not in r09_dev_keys, x["pair_id"]))
        rep = dict(members_sorted[0])
        rep["in_r09_dev"] = (rep["task"], rep["pair_id"]) in r09_dev_keys
        rep["equivalent_pair_ids"] = [m["pair_id"] for m in members_sorted]
        selected_dev.append(rep)
        dev_equivalence.append({
            "task": rep["task"],
            "canonical_pair_id": rep["pair_id"],
            "initial_condition_id": rep["initial_condition_id"],
            "failure_mode": rep["failure_mode"],
            "prompt_sha256": sha,
            "input_tokens": rep["input_tokens"],
            "equivalent_pair_ids": [m["pair_id"] for m in members_sorted],
            "multiplicity": len(members_sorted),
        })

    # Verify all 4 R09 dev keys are preserved in selected_dev.
    if not r09_dev_keys <= {(r["task"], r["pair_id"]) for r in selected_dev}:
        raise ValueError("selected unique fitting dev set failed to retain all 4 R09 dev cases")

    # 3. Pick 4 new unique dev review items (distinct from R09 dev prompts & ICs) for Round-2 correction packet.
    selected_dev_review: list[dict[str, Any]] = []
    used_dev_review_ics: set[tuple[str, str]] = set(r09_dev_ics)
    for cell, quota in sorted(dev_review_quotas.items()):
        pool = [
            row for row in selected_dev
            if (row["task"], row["failure_mode"]) == cell
            and row["prompt_sha256"] not in r09_dev_prompts
        ]
        if len(pool) < quota:
            raise ValueError(f"insufficient non-R09 unique dev prompts for review cell {cell}")
        for _ in range(quota):
            best = min(
                pool,
                key=lambda x: (
                    (x["task"], x["initial_condition_id"]) in used_dev_review_ics,
                    x["input_tokens"],
                    x["pair_id"],
                ),
            )
            pool.remove(best)
            selected_dev_review.append({
                "task": best["task"],
                "pair_id": best["pair_id"],
                "split": "dev",
                "initial_condition_id": best["initial_condition_id"],
                "failure_mode": best["failure_mode"],
                "input_tokens": best["input_tokens"],
                "prompt_sha256": best["prompt_sha256"],
            })
            used_dev_review_ics.add((best["task"], best["initial_condition_id"]))

    # 4. Cross-check strict train/dev IC disjointness and verify every selected BT file directly.
    for task in TASKS:
        t_ics = {r["initial_condition_id"] for r in selected_train if r["task"] == task}
        d_ics = {r["initial_condition_id"] for r in selected_dev if r["task"] == task}
        if t_ics & d_ics:
            raise ValueError(f"train/dev initial condition overlap in {task}: {t_ics & d_ics}")

    all_checked = selected_train + selected_dev
    if len({r["prompt_sha256"] for r in all_checked}) != len(all_checked):
        raise ValueError("duplicate prompt_sha256 detected across selected train + dev sets")

    for row in all_checked:
        bt_path = _bt_path(bt_dir, row["task"], row["pair_id"], bt_subdir)
        tree = PairedBehaviorTree.model_validate_json(_file(bt_path).read_bytes())
        meta = split_index[(row["task"], row["pair_id"])]
        if (tree.metadata.task.value != row["task"]
                or tree.metadata.pair_id != row["pair_id"]
                or tree.metadata.failure_mode.value != meta["failure_mode"]):
            raise ValueError(f"BT metadata disagrees with dataset manifest: {row['task']}/{row['pair_id']}")
        prompt = build_prompt(tree, "main", serialization="telemetry_columnar_v1", template_dir=template_dir)
        if prompt.prompt_sha256 != row["prompt_sha256"]:
            raise ValueError(f"BT prompt_sha256 disagrees with token budget: {row['task']}/{row['pair_id']}")

    return {
        "schema_version": 1,
        "kind": "round2_on_policy_rollout_cohort",
        "dataset_manifest_sha256": fingerprint(manifest_path)["sha256"],
        "r09_cohort_sha256": fingerprint(r09_cohort_path)["sha256"],
        "synthetic": False,
        "test_data_used": False,
        "context_tokens": context_tokens,
        "reserved_output_tokens": reserved_output_tokens,
        "selection_policy": "strict_49k_unique_prompts_disjoint_from_r09_new_ics_first_v1",
        "counts": {
            "train_rollout": len(selected_train),
            "dev_eval_unique": len(selected_dev),
            "dev_eval_equivalent_total": sum(e["multiplicity"] for e in dev_equivalence),
            "dev_review_subset": len(selected_dev_review),
            "round2_review_packet_total": len(selected_train) + len(selected_dev_review),
        },
        "train_mode_counts": dict(Counter(f"{r['task']}:{r['failure_mode']}" for r in selected_train)),
        "dev_mode_counts": dict(Counter(f"{r['task']}:{r['failure_mode']}" for r in selected_dev)),
        "train_rollout_pairs": selected_train,
        "dev_eval_pairs": selected_dev,
        "dev_review_pairs": selected_dev_review,
        "dev_prompt_equivalence": dev_equivalence,
    }


def _validate_adapter(
    *,
    adapter_spec_path: Path,
    inference_config_path: Path,
    tokenizer_lock_path: Path,
    template_dir: Path | None = None,
) -> Any:
    cfg = load_llm_config(inference_config_path)
    if (cfg.quantization != "bnb_nf4_bf16_v1" or cfg.dtype != "bfloat16"
            or cfg.device != "cuda" or not cfg.local_files_only
            or cfg.prompt_serialization != "telemetry_columnar_v1"
            or cfg.decoding_constraint != "observed_json_v2"
            or cfg.context_window_tokens != CONTEXT_TOKENS
            or cfg.max_new_tokens != RESERVED_OUTPUT_TOKENS):
        raise ValueError("Round-2 rollout requires the exact cache-only CUDA NF4/BF16 49k inference config")
    lock = loads(_file(tokenizer_lock_path).read_bytes())
    spec = AdapterSpec.model_validate(loads(_file(adapter_spec_path).read_bytes()))
    template_bytes = ((template_dir or DEFAULT_TEMPLATE_DIR) / TEMPLATE_FILENAMES[ModelVariant.MAIN]).read_bytes()
    if (spec.base_model_id != cfg.model_id or spec.base_revision != cfg.revision
            or spec.trained_variant != "main"
            or spec.prompt_serialization != cfg.prompt_serialization
            or spec.output_protocol != cfg.decoding_constraint
            or spec.response_policy != cfg.response_policy
            or spec.dtype != cfg.dtype or spec.quantization != cfg.quantization
            or (spec.tokenizer_id, spec.tokenizer_revision) != (lock["model_id"], lock["revision"])
            or spec.tokenizer_inventory_sha256 != digest(lock["files"])
            or spec.prompt_template_sha256 != hashlib.sha256(template_bytes).hexdigest()):
        raise ValueError("adapter specification does not match inference config, tokenizer lock, or prompt template")
    return verify_adapter(adapter_spec_path, expected=spec.compatibility())


def verify_payload(root: Path | str) -> dict[str, Any]:
    """Verify a portable Round-2 rollout + dev eval payload without external paths."""
    root = Path(root)
    expected: dict[str, str] = {}
    for line in _file(root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if not re.fullmatch(r"[0-9a-f]{64}  [^\n]+", line):
            raise ValueError("invalid payload checksum entry")
        file_digest, name = line.split("  ", 1)
        _relative(name)
        if name in expected or name == "SHA256SUMS":
            raise ValueError("duplicate or self-referencing checksum entry")
        expected[name] = file_digest
    actual = _inventory(root, exclude_top=("results",))
    actual.pop("SHA256SUMS", None)
    if {name: value["sha256"] for name, value in actual.items()} != expected:
        raise ValueError("transfer payload file set or checksums differ")

    source = loads((root / "source.json").read_bytes())
    if _inventory(root / "source") != source["files"]:
        raise ValueError("frozen source file set or bytes differ")
    if fingerprint(root / "source.tar") != source["archive"]:
        raise ValueError("frozen source archive changed")

    transfer = loads((root / "transfer_manifest.json").read_bytes())
    plan = loads((root / "plan.json").read_bytes())
    cohort = loads((root / "inputs/rollout_cohort.json").read_bytes())
    manifest = loads((root / "inputs/dataset_manifest.json").read_bytes())
    split_index = _split_index(manifest)

    if (transfer.get("kind") != "round2_on_policy_rollout_and_dev_eval"
            or transfer.get("retraining_performed") is not False
            or transfer.get("test_data_used") is not False
            or transfer.get("plan") != fingerprint(root / "plan.json")
            or transfer.get("source_manifest") != fingerprint(root / "source.json")
            or transfer.get("adapter_spec") != fingerprint(root / "inputs/adapter/adapter_spec.json")
            or plan.get("status") != "ready_for_round2_rollout_and_dev_eval"
            or cohort.get("dataset_manifest_sha256") != fingerprint(root / "inputs/dataset_manifest.json")["sha256"]
            or cohort.get("test_data_used") is not False
            or cohort.get("synthetic") is not False
            or (root / "run_round2_rollout.sh").read_bytes() != (root / "source/scripts/run_round2_rollout.sh").read_bytes()):
        raise ValueError("portable Round-2 rollout plan/source/runner/adapter contract differs")

    verified = _validate_adapter(
        adapter_spec_path=root / "inputs/adapter/adapter_spec.json",
        inference_config_path=root / "source" / INFERENCE_CONFIG,
        tokenizer_lock_path=root / "source" / TOKENIZER_LOCK,
        template_dir=root / "source/configs/prompts",
    )

    # Verify both BT directories match the exact declared cohort with zero test leakage or prompt drift.
    template_dir = root / "source/configs/prompts"
    for subdir, rows, expected_split in (
        ("train-rollout", cohort["train_rollout_pairs"], "train"),
        ("dev-eval", cohort["dev_eval_pairs"], "dev"),
    ):
        for task in TASKS:
            task_rows = {r["pair_id"]: r for r in rows if r["task"] == task}
            bt_dir = root / "inputs" / subdir / task / "bt"
            if bt_dir.is_symlink() or not bt_dir.is_dir():
                raise ValueError(f"missing BT directory: {bt_dir}")
            bt_files = sorted(bt_dir.glob("pair_*_bt.json"))
            if {p.name for p in bt_files} != {f"pair_{pid}_bt.json" for pid in task_rows}:
                raise ValueError(f"BT file set differs from cohort for {subdir}/{task}")
            for bt_file in bt_files:
                tree = PairedBehaviorTree.model_validate_json(_file(bt_file).read_bytes())
                row = task_rows[tree.metadata.pair_id]
                meta = split_index.get((task, tree.metadata.pair_id))
                if (meta is None or meta["split"] != expected_split
                        or str(meta["initial_condition_id"]) != str(row["initial_condition_id"])
                        or row["input_tokens"] + cohort["reserved_output_tokens"] > cohort["context_tokens"]):
                    raise ValueError(f"split, group, or token budget violation: {subdir}/{task}/{tree.metadata.pair_id}")
                prompt = build_prompt(tree, "main", serialization="telemetry_columnar_v1", template_dir=template_dir)
                if prompt.prompt_sha256 != row["prompt_sha256"]:
                    raise ValueError(f"BT prompt hash differs from cohort: {subdir}/{task}/{tree.metadata.pair_id}")

    return {
        "status": "verified_portable_round2_rollout_payload",
        "sha256sum_files": len(expected),
        "source_files_verified": len(source["files"]),
        "adapter_id": verified.spec.adapter_id,
        "adapter_spec_sha256": verified.spec_sha256,
        "adapter_weights_sha256": verified.spec.files["adapter/adapter_model.safetensors"].sha256,
        "counts": cohort["counts"],
        "retraining_performed": False,
        "test_data_used": False,
    }


def verify_transfer(archive_path: Path | str, expected_name: str) -> dict[str, Any]:
    _relative(expected_name)
    if len(PurePosixPath(expected_name).parts) != 1:
        raise ValueError("expected archive root must be one directory name")
    with tempfile.TemporaryDirectory(prefix="cmsc723-round2-rollout-verify-") as temporary:
        target = Path(temporary).resolve()
        with tarfile.open(archive_path, "r:gz") as archive:
            seen = set()
            for member in archive.getmembers():
                path = _relative(member.name)
                if (not member.isfile() or member.name in seen or len(path.parts) < 2
                        or path.parts[0] != expected_name or path.parts[1] in ("results", ".venv-training")):
                    raise ValueError("unsafe, duplicate or unexpected transfer member")
                seen.add(member.name)
            archive.extractall(target, filter="data")
        result = verify_payload(target / expected_name)
        return {**result, "status": "verified_fresh_extraction", "archive": fingerprint(archive_path)}


def package_round2_rollout(
    *,
    root: Path,
    manifest_path: Path,
    train_budget_path: Path,
    dev_budget_path: Path,
    r09_cohort_path: Path,
    bt_dir: Path,
    recovered_dir: Path,
    output_dir: Path,
    bt_subdir: str = "enriched-bt",
    train_quotas: dict[tuple[str, str], int] | None = None,
    dev_review_quotas: dict[tuple[str, str], int] | None = None,
) -> dict[str, Any]:
    root = Path(root).resolve()
    output = Path(output_dir)
    if output.exists() or output.is_symlink():
        raise ValueError("rollout output directory must be absent")
    if not re.fullmatch(r"dpo-round2-rollout-[0-9]{8}-r[0-9]+", output.name):
        raise ValueError("use a fresh dpo-round2-rollout-YYYYMMDD-rN output directory")
    output = output.resolve()

    names = _source_names(root)
    if any(name not in names for name in REQUIRED_SOURCE):
        missing = [name for name in REQUIRED_SOURCE if name not in names]
        raise ValueError(f"required Round-2 rollout source/config/runner files are missing: {missing}")

    adapter_pkg = Path(recovered_dir).resolve() / "package"
    adapter_spec_src = adapter_pkg / "adapter_spec.json"
    verified_adapter = _validate_adapter(
        adapter_spec_path=adapter_spec_src,
        inference_config_path=root / INFERENCE_CONFIG,
        tokenizer_lock_path=root / TOKENIZER_LOCK,
        template_dir=root / "configs/prompts",
    )

    cohort = select_round2_cohorts(
        manifest_path=manifest_path,
        train_budget_path=train_budget_path,
        dev_budget_path=dev_budget_path,
        r09_cohort_path=r09_cohort_path,
        bt_dir=bt_dir,
        bt_subdir=bt_subdir,
        template_dir=root / "configs/prompts",
        train_quotas=train_quotas,
        dev_review_quotas=dev_review_quotas,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix="." + output.name + "-", dir=output.parent))
    originals: dict[str, dict[str, Any]] = {}
    try:
        payload = temporary / output.name
        payload.mkdir()
        for name in names:
            _copy(root / name, payload / "source" / name, originals)
        source_receipt = {
            "schema_version": 1,
            "snapshot_kind": "exact_working_tree_files_v1",
            "git_revision": _git(root, "rev-parse", "HEAD").strip(),
            "working_tree_status": _git(root, "status", "--porcelain"),
            "files": _inventory(payload / "source"),
        }
        archive_tree(payload / "source", payload / "source.tar")
        source_receipt["archive"] = fingerprint(payload / "source.tar")
        write_json(payload / "source.json", source_receipt)
        _copy(root / "scripts/run_round2_rollout.sh", payload / "run_round2_rollout.sh")

        _copy(manifest_path, payload / "inputs/dataset_manifest.json", originals)
        write_json(payload / "inputs/rollout_cohort.json", cohort)

        for subdir, rows in (("train-rollout", cohort["train_rollout_pairs"]),
                             ("dev-eval", cohort["dev_eval_pairs"])):
            for row in rows:
                src_bt = _bt_path(bt_dir, row["task"], row["pair_id"], bt_subdir)
                dst_bt = payload / "inputs" / subdir / row["task"] / "bt" / f"pair_{row['pair_id']}_bt.json"
                _copy(src_bt, dst_bt, originals)

        for rel_name in sorted(verified_adapter.spec.files):
            _copy(adapter_pkg / rel_name, payload / "inputs/adapter" / rel_name, originals)
        _copy(adapter_spec_src, payload / "inputs/adapter/adapter_spec.json", originals)

        plan = {
            "schema_version": 1,
            "kind": "round2_on_policy_rollout_and_dev_eval",
            "status": "ready_for_round2_rollout_and_dev_eval",
            "variant": "main",
            "inference_config": "source/" + INFERENCE_CONFIG,
            "adapter_spec": "inputs/adapter/adapter_spec.json",
            "adapter_id": verified_adapter.spec.adapter_id,
            "adapter_weights_sha256": verified_adapter.spec.files["adapter/adapter_model.safetensors"].sha256,
            "dataset_manifest": "inputs/dataset_manifest.json",
            "rollout_cohort": "inputs/rollout_cohort.json",
            "counts": cohort["counts"],
            "context_tokens": CONTEXT_TOKENS,
            "reserved_output_tokens": RESERVED_OUTPUT_TOKENS,
            "retraining_performed": False,
            "test_data_used": False,
            "stages": [
                "kernel (49k fused SDPA probe)",
                "train-rollout (24 brand-new unique train pairs, R09 adapter enabled)",
                "dev-control (24 unique fitting dev prompts, R09 adapter disabled)",
                "dev-after (24 unique fitting dev prompts, R09 adapter enabled)",
            ],
        }
        write_json(payload / "plan.json", plan)
        transfer_manifest = {
            "schema_version": 1,
            "kind": "round2_on_policy_rollout_and_dev_eval",
            "retraining_performed": False,
            "test_data_used": False,
            "source_manifest": fingerprint(payload / "source.json"),
            "plan": fingerprint(payload / "plan.json"),
            "adapter_spec": fingerprint(payload / "inputs/adapter/adapter_spec.json"),
            "adapter_provenance": verified_adapter.provenance(),
            "rollout_cohort": fingerprint(payload / "inputs/rollout_cohort.json"),
        }
        write_json(payload / "transfer_manifest.json", transfer_manifest)

        check_sources([{"path": path, **fp} for path, fp in originals.items()])
        _write_sums(payload)
        archive = temporary / (output.name + ".tar.gz")
        archive_tree(payload, archive, prefix=output.name + "/", compressed=True)
        (temporary / (archive.name + ".sha256")).write_text(
            f"{fingerprint(archive)['sha256']}  {archive.name}\n",
            encoding="utf-8",
        )
        verified = verify_transfer(archive, output.name)
        write_json(temporary / "transfer-verification.json", verified)
        if output.exists() or output.is_symlink():
            raise ValueError("rollout output directory appeared during packaging")
        os.rename(temporary, output)
        return {**verified, "output_dir": str(output), "archive_path": str(output / archive.name)}
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--train-budget", type=Path, required=True)
    parser.add_argument("--dev-budget", type=Path, required=True)
    parser.add_argument("--r09-cohort", type=Path, required=True)
    parser.add_argument("--bt-dir", type=Path, required=True)
    parser.add_argument("--recovered-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = package_round2_rollout(
            root=args.root,
            manifest_path=args.manifest,
            train_budget_path=args.train_budget,
            dev_budget_path=args.dev_budget,
            r09_cohort_path=args.r09_cohort,
            bt_dir=args.bt_dir,
            recovered_dir=args.recovered_dir,
            output_dir=args.output_dir,
        )
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"Round-2 rollout packaging error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "status": report["status"],
        "adapter_id": report["adapter_id"],
        "sha256sum_files": report["sha256sum_files"],
        "counts": report["counts"],
        "archive_path": report["archive_path"],
    }, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
