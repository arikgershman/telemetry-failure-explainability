#!/usr/bin/env python
"""Combine Round-1 + Round-2 human-reviewed preferences and package verified R12 training + dev eval.

Strict guarantees:
  - Imports all Round-2 completed reviews via preference_review.import_preference_decisions
    (requiring complete, undisputed, human-reviewed coverage).
  - Verifies Round-1 reviewed.jsonl byte-for-byte against R09's immutable training_manifest.json.
  - Merges Round-1 (8 train + 4 dev) + Round-2 (24 train + 4 dev) into 32 train + 8 dev = 40
    unique-prompt reviewed preferences with zero duplicate identities, zero duplicate annotation IDs,
    zero train/dev initial-condition leakage, and zero test data.
  - Formats with production prepare_training_data (telemetry_columnar_v1 + observed_json_v2) and
    audits all 40 complete token sequences <= 49,152 with the exact byte-locked Llama-3.1 tokenizer.
  - Packages all 24 unique fitting dev prompts (matching R11) for post-training 3-way comparison
    (Pre-DPO Base vs Round-1 R09 vs Round-2 R12), with zero test data.
"""
from __future__ import annotations

import argparse
from collections import Counter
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

from telemetry_reasoning.eval.review import check_sources, loads, read_jsonl
from telemetry_reasoning.experiments import load_cpu_tokenizer
from telemetry_reasoning.models.llm import load_llm_config
from telemetry_reasoning.models.preference_review import import_preference_decisions
from telemetry_reasoning.models.prompts import build_prompt
from telemetry_reasoning.models.training import check_training, load_training_config
from telemetry_reasoning.models.training_data import _bt_path, _split_index, prepare_training_data, verify_training_data
from telemetry_reasoning.models.training_qualification import _probe_shapes, audit_complete_sequences
from telemetry_reasoning.schemas import PairedBehaviorTree


TRAIN_CONFIG = "configs/training-dpo-round2-49k-v1.yaml"
DATA_CONFIG = "configs/training-data-v2.yaml"
INFERENCE_CONFIG = "configs/llm-dpo-pilot-49k-v1.yaml"
TOKENIZER_LOCK = "configs/tokenizer-llama31.json"
TASKS = ("pick_up_object", "transport_object")
CONTEXT_TOKENS = 49152
RESERVED_OUTPUT_TOKENS = 2048

REQUIRED_SOURCE = (
    TRAIN_CONFIG,
    DATA_CONFIG,
    INFERENCE_CONFIG,
    TOKENIZER_LOCK,
    "scripts/run_round2_train.sh",
    "scripts/execute_round2_train.py",
    "scripts/prepare_round2_train.py",
    "scripts/verify_round2_train.py",
    "scripts/package_training_capacity.py",
    "scripts/qualify_training.py",
    "scripts/train_adapter.py",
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


def _check_config_alignment(train_cfg_path: Path, llm_cfg_path: Path) -> None:
    train_cfg = load_training_config(train_cfg_path)
    llm_cfg = load_llm_config(llm_cfg_path)
    if (train_cfg.profile != "cuda_bnb_nf4_dpo_20261120"
            or (train_cfg.model_id, train_cfg.revision, train_cfg.dtype, train_cfg.quantization,
                train_cfg.output_protocol, train_cfg.response_policy)
            != (llm_cfg.model_id, llm_cfg.revision, llm_cfg.dtype, llm_cfg.quantization,
                llm_cfg.decoding_constraint, llm_cfg.response_policy)
            or train_cfg.max_length > llm_cfg.context_window_tokens
            or llm_cfg.prompt_serialization != "telemetry_columnar_v1"):
        raise ValueError("Round-2 training config and inference config do not align")


def _copy_locked_tokenizer(tokenizer_dir: Path, destination: Path, lock_path: Path, originals: dict[str, dict[str, Any]]) -> dict[str, Any]:
    tok_root = Path(tokenizer_dir).resolve()
    expected_lock = loads(_file(lock_path).read_bytes())
    for name in sorted(expected_lock["files"]):
        _relative(name)
        _copy(tok_root / name, destination / name, originals)
    _, verified_lock = load_cpu_tokenizer(destination)
    if verified_lock != expected_lock:
        raise ValueError("copied tokenizer failed lock verification")
    return expected_lock


def verify_payload(job_root: Path | str) -> dict[str, Any]:
    """Verify portable SHA256SUMS, source inventory, reviewed-data export, tokenizer lock, and 24 dev BTs."""
    root = Path(job_root).resolve()
    sums_path = _file(root / "SHA256SUMS")
    expected: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if "  " not in line:
            raise ValueError("invalid SHA256SUMS line")
        digest_hex, name = line.split("  ", 1)
        _relative(name)
        if name in expected or re.fullmatch(r"[0-9a-f]{64}", digest_hex) is None:
            raise ValueError("duplicate or invalid SHA256SUMS entry")
        expected[name] = digest_hex
    if not expected:
        raise ValueError("empty SHA256SUMS")

    actual = _inventory(root, exclude_top=("results",))
    if set(actual) != set(expected) | {"SHA256SUMS"}:
        raise ValueError("Round-2 train payload files differ from SHA256SUMS inventory")
    for name, digest_hex in expected.items():
        if actual[name]["sha256"] != digest_hex:
            raise ValueError(f"Round-2 train payload file hash mismatch: {name}")

    source = loads(_file(root / "source.json").read_bytes())
    if (source.get("schema_version") != 1
            or source.get("files") != _inventory(root / "source")
            or source.get("archive") != fingerprint(root / "source.tar")):
        raise ValueError("source.json does not match extracted source tree or source.tar")

    plan = loads(_file(root / "plan.json").read_bytes())
    transfer = loads(_file(root / "transfer_manifest.json").read_bytes())
    cohort = loads(_file(root / "inputs/dev_eval_cohort.json").read_bytes())
    dataset = loads(_file(root / "inputs/dataset_manifest.json").read_bytes())
    split_index = _split_index(dataset)

    if (transfer.get("schema_version") != 1
            or transfer.get("kind") != "round2_reviewed_dpo_train_and_dev_eval"
            or transfer.get("test_data_used") is not False
            or transfer.get("source_manifest") != fingerprint(root / "source.json")
            or transfer.get("plan") != fingerprint(root / "plan.json")
            or transfer.get("dev_eval_cohort") != fingerprint(root / "inputs/dev_eval_cohort.json")
            or transfer.get("dataset_summary") != fingerprint(root / "inputs/dataset_summary.json")
            or plan.get("status") != "ready_for_round2_dpo_train_and_dev_eval"
            or cohort.get("dataset_manifest_sha256") != fingerprint(root / "inputs/dataset_manifest.json")["sha256"]
            or cohort.get("test_data_used") is not False
            or cohort.get("synthetic") is not False
            or (root / "run_round2_train.sh").read_bytes() != (root / "source/scripts/run_round2_train.sh").read_bytes()):
        raise ValueError("portable Round-2 training plan/source/runner/manifest contract differs")

    _check_config_alignment(root / "source" / TRAIN_CONFIG, root / "source" / INFERENCE_CONFIG)

    data_receipt = verify_training_data(root / "inputs/reviewed-data", check_inputs=False)
    if (data_receipt.get("training_acceptance") != "reviewed_annotations_supplied"
            or data_receipt.get("preference_mode") != "human_reviewed"
            or data_receipt.get("excluded_splits") != ["test"]
            or data_receipt.get("rows") != plan.get("reviewed_rows")):
        raise ValueError("portable reviewed-data export differs from declared plan")

    pinned_tok_lock = loads(_file(root / "source" / TOKENIZER_LOCK).read_bytes())
    tok_dir = root / "inputs/tokenizer"
    actual_tok_files = {p.relative_to(tok_dir).as_posix() for p in tok_dir.rglob("*") if p.is_file()}
    if actual_tok_files != set(pinned_tok_lock["files"]):
        raise ValueError("copied tokenizer inventory differs from pinned lock")
    for fname, meta in pinned_tok_lock["files"].items():
        fp = fingerprint(tok_dir / fname)
        if fp["sha256"] != meta["sha256"] or fp["size_bytes"] != meta["size_bytes"]:
            raise ValueError(f"copied tokenizer file mismatch: {fname}")

    template_dir = root / "source/configs/prompts"
    dev_rows = cohort["dev_eval_pairs"]
    for task in TASKS:
        task_rows = {r["pair_id"]: r for r in dev_rows if r["task"] == task}
        bt_dir = root / "inputs/dev-eval" / task / "bt"
        if bt_dir.is_symlink() or not bt_dir.is_dir():
            raise ValueError(f"missing dev-eval BT directory: {bt_dir}")
        bt_files = sorted(bt_dir.glob("pair_*_bt.json"))
        if {p.name for p in bt_files} != {f"pair_{pid}_bt.json" for pid in task_rows}:
            raise ValueError(f"dev-eval BT file set differs from cohort for {task}")
        for bt_file in bt_files:
            tree = PairedBehaviorTree.model_validate_json(_file(bt_file).read_bytes())
            row = task_rows[tree.metadata.pair_id]
            meta = split_index.get((task, tree.metadata.pair_id))
            if (meta is None or meta["split"] != "dev"
                    or str(meta["initial_condition_id"]) != str(row["initial_condition_id"])
                    or row["input_tokens"] + cohort["reserved_output_tokens"] > cohort["context_tokens"]):
                raise ValueError(f"dev-eval split/group/budget violation: {task}/{tree.metadata.pair_id}")
            prompt = build_prompt(tree, "main", serialization="telemetry_columnar_v1", template_dir=template_dir)
            if prompt.prompt_sha256 != row["prompt_sha256"]:
                raise ValueError(f"dev-eval BT prompt hash differs from cohort: {task}/{tree.metadata.pair_id}")

    return {
        "status": "verified_portable_round2_train_payload",
        "sha256sum_files": len(expected),
        "source_files_verified": len(source["files"]),
        "reviewed_rows": data_receipt["rows"],
        "dev_eval_unique_prompts": len(dev_rows),
        "test_data_used": False,
    }


def verify_transfer(archive_path: Path | str, expected_name: str) -> dict[str, Any]:
    _relative(expected_name)
    if len(PurePosixPath(expected_name).parts) != 1:
        raise ValueError("expected archive root must be one directory name")
    with tempfile.TemporaryDirectory(prefix="cmsc723-round2-train-verify-") as temporary:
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


def package_round2_train(
    *,
    root: Path,
    manifest_path: Path,
    bt_dir: Path,
    tokenizer_dir: Path,
    r1_reviewed_path: Path,
    r1_training_manifest_path: Path,
    r2_packet_dir: Path,
    r2_decisions_dir: Path,
    r11_cohort_path: Path,
    output_dir: Path,
    bt_subdir: str = "enriched-bt",
    expected_r1_rows: dict[str, int] | None = None,
    expected_r2_rows: dict[str, int] | None = None,
) -> dict[str, Any]:
    root = Path(root).resolve()
    output = Path(output_dir)
    if output.exists() or output.is_symlink():
        raise ValueError("Round-2 train output directory must be absent")
    if not re.fullmatch(r"dpo-round2-train-[0-9]{8}-r[0-9]+", output.name):
        raise ValueError("use a fresh dpo-round2-train-YYYYMMDD-rN output directory")
    output = output.resolve()

    expected_r1 = expected_r1_rows or {"train": 8, "dev": 4}
    expected_r2 = expected_r2_rows or {"train": 24, "dev": 4}

    names = _source_names(root)
    missing_source = [name for name in REQUIRED_SOURCE if name not in names]
    if missing_source:
        raise ValueError(f"required Round-2 training source/config/runner files are missing: {missing_source}")

    _check_config_alignment(root / TRAIN_CONFIG, root / INFERENCE_CONFIG)
    train_cfg = load_training_config(root / TRAIN_CONFIG)

    dataset = loads(_file(manifest_path).read_bytes())
    if dataset.get("synthetic") is True or dataset.get("release_status") != "certified":
        raise ValueError("Round-2 training requires the certified non-synthetic dataset manifest")
    split_index = _split_index(dataset)
    manifest_fp = fingerprint(manifest_path)

    # Verify Round-1 reviewed.jsonl byte-for-byte against R09's immutable training_manifest.json.
    r1_manifest = loads(_file(r1_training_manifest_path).read_bytes())
    r1_fp = fingerprint(r1_reviewed_path)
    r1_manifest_inputs = r1_manifest.get("inputs") or []
    if not r1_manifest_inputs or r1_manifest_inputs[0].get("sha256") != r1_fp["sha256"]:
        raise ValueError("Round-1 reviewed.jsonl SHA-256 differs from R09 training_manifest.json")

    r2_decision_files = sorted(Path(r2_decisions_dir).glob("*.jsonl"))
    if not r2_decision_files:
        raise ValueError(f"no Round-2 decision JSONL files found in {r2_decisions_dir}")

    r11_cohort = loads(_file(r11_cohort_path).read_bytes())
    if r11_cohort.get("dataset_manifest_sha256") != manifest_fp["sha256"]:
        raise ValueError("R11 cohort dataset manifest hash differs from supplied manifest")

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
        _copy(root / "scripts/run_round2_train.sh", payload / "run_round2_train.sh")

        _copy(manifest_path, payload / "inputs/dataset_manifest.json", originals)
        _copy_locked_tokenizer(tokenizer_dir, payload / "inputs/tokenizer", root / TOKENIZER_LOCK, originals)

        # Copy immutable Round-1 reviewed.jsonl and freshly import Round-2 completed reviews.
        reviews_dir = payload / "inputs/reviews"
        reviews_dir.mkdir(parents=True, exist_ok=True)
        _copy(r1_reviewed_path, reviews_dir / "round1_reviewed.jsonl", originals)
        for df in r2_decision_files:
            originals[str(df.resolve())] = fingerprint(df)

        r2_import_dir = reviews_dir / "round2-imported"
        r2_import_receipt = import_preference_decisions(r2_packet_dir, r2_decision_files, r2_import_dir)
        if (r2_import_receipt.get("training_acceptance") != "reviewed_annotations_supplied"
                or r2_import_receipt.get("missing_items")
                or r2_import_receipt.get("disputed_items")
                or r2_import_receipt.get("nonordered_items")
                or r2_import_receipt.get("rows_by_variant") != {"main": expected_r2}):
            raise ValueError(f"Round-2 review import incomplete or unexpected: {r2_import_receipt}")

        r1_lines = (reviews_dir / "round1_reviewed.jsonl").read_text(encoding="utf-8").splitlines()
        r2_lines = (r2_import_dir / "reviewed.jsonl").read_text(encoding="utf-8").splitlines()
        r1_rows = [loads(line) for line in r1_lines if line.strip()]
        r2_rows = [loads(line) for line in r2_lines if line.strip()]

        r1_counts = Counter(r["preference_provenance"]["split"] for r in r1_rows)
        if dict(r1_counts) != expected_r1:
            raise ValueError(f"Round-1 reviewed split counts differ from expected {expected_r1}: {dict(r1_counts)}")

        # Strict cross-round uniqueness, group separation, and non-test assertions.
        all_rows = r1_rows + r2_rows
        seen_keys: set[tuple[str, str, str]] = set()
        seen_aids: set[str] = set()
        seen_prompts: set[str] = set()
        ic_splits: dict[tuple[str, str], str] = {}
        r1_dev_keys: set[tuple[str, str]] = set()
        r2_dev_keys: set[tuple[str, str]] = set()
        for round_tag, rows in (("round1", r1_rows), ("round2", r2_rows)):
            for row in rows:
                prov = row["preference_provenance"]
                key = (row["task"], row["pair_id"], row["model_variant"])
                if row["model_variant"] != "main":
                    raise ValueError(f"unexpected non-main variant in {round_tag}: {key}")
                if prov.get("kind") != "human_reviewed" or prov.get("packet_review_complete") is not True:
                    raise ValueError(f"non-human or incomplete provenance in {round_tag}: {key}")
                if key in seen_keys:
                    raise ValueError(f"duplicate (task, pair_id, variant) across rounds: {key}")
                seen_keys.add(key)
                aid = prov["annotation_id"]
                if aid in seen_aids:
                    raise ValueError(f"duplicate annotation_id across rounds: {aid}")
                seen_aids.add(aid)
                psha = prov["prompt_sha256"]
                if psha in seen_prompts:
                    raise ValueError(f"duplicate prompt_sha256 across rounds: {key}")
                seen_prompts.add(psha)
                meta = split_index.get((row["task"], row["pair_id"]))
                if meta is None or meta["split"] == "test" or meta["split"] != prov["split"]:
                    raise ValueError(f"test leakage or split mismatch in {round_tag}: {key}")
                ic_group = (row["task"], str(meta["initial_condition_id"]))
                if ic_splits.get(ic_group, meta["split"]) != meta["split"]:
                    raise ValueError(f"initial-condition group crosses train/dev: {ic_group}")
                ic_splits[ic_group] = meta["split"]
                if meta["split"] == "dev":
                    (r1_dev_keys if round_tag == "round1" else r2_dev_keys).add((row["task"], row["pair_id"]))

        merged_path = reviews_dir / "merged_reviewed.jsonl"
        merged_path.write_text("\n".join([*r1_lines, *r2_lines]) + "\n", encoding="utf-8")

        reviewed_data_dir = payload / "inputs/reviewed-data"
        data_receipt = prepare_training_data(
            bt_dir=bt_dir,
            preferences=merged_path,
            manifest_path=manifest_path,
            output_dir=reviewed_data_dir,
            bt_subdir=bt_subdir,
            template_dir=root / "configs/prompts",
            config_path=root / DATA_CONFIG,
            prompt_serialization="telemetry_columnar_v1",
            response_serialization="observed_json_v2",
        )
        verify_training_data(reviewed_data_dir, check_inputs=False)

        # Full CPU check_training + exact Llama-3.1 sequence & probe audit on the portable payload!
        check_report, chosen_rows = check_training(
            reviewed_data_dir,
            payload / "source" / TRAIN_CONFIG,
            "main",
            payload / "results/training",
            tokenizer_dir=payload / "inputs/tokenizer",
        )
        tok, _ = load_cpu_tokenizer(payload / "inputs/tokenizer")
        tok.pad_token = tok.eos_token
        sequences, lengths = audit_complete_sequences(chosen_rows, tok, train_cfg.max_length)
        probe_indices = _probe_shapes(sequences)

        # Copy all 24 unique fitting dev prompts from R11's verified cohort with dev_membership tags.
        dev_eval_pairs: list[dict[str, Any]] = []
        template_dir = root / "configs/prompts"
        for row in r11_cohort["dev_eval_pairs"]:
            task, pid = row["task"], row["pair_id"]
            meta = split_index.get((task, pid))
            if meta is None or meta["split"] != "dev":
                raise ValueError(f"non-dev pair in dev_eval_pairs: {(task, pid)}")
            src_bt = _bt_path(bt_dir, task, pid, bt_subdir)
            dst_bt = payload / "inputs/dev-eval" / task / "bt" / f"pair_{pid}_bt.json"
            _copy(src_bt, dst_bt, originals)
            tree = PairedBehaviorTree.model_validate_json(dst_bt.read_bytes())
            prompt = build_prompt(tree, "main", serialization="telemetry_columnar_v1", template_dir=template_dir)
            if prompt.prompt_sha256 != row["prompt_sha256"]:
                raise ValueError(f"dev-eval prompt hash drift: {(task, pid)}")
            membership = (
                "r09_dev_packet" if (task, pid) in r1_dev_keys
                else "round2_dev_packet" if (task, pid) in r2_dev_keys
                else "unreviewed_dev"
            )
            dev_eval_pairs.append({**row, "dev_membership": membership})

        dev_eval_cohort = {
            "schema_version": 1,
            "kind": "round2_train_dev_eval_cohort",
            "synthetic": False,
            "test_data_used": False,
            "dataset_manifest_sha256": manifest_fp["sha256"],
            "source_r11_cohort_sha256": fingerprint(r11_cohort_path)["sha256"],
            "context_tokens": CONTEXT_TOKENS,
            "reserved_output_tokens": RESERVED_OUTPUT_TOKENS,
            "counts": {
                "dev_eval_unique_prompts": len(dev_eval_pairs),
                "dev_eval_total_fitting_pairs": sum(e["multiplicity"] for e in r11_cohort["dev_prompt_equivalence"]),
                "dev_eval_by_membership": dict(sorted(Counter(r["dev_membership"] for r in dev_eval_pairs).items())),
                "dev_eval_by_task_mode": dict(sorted(
                    (f"{k[0]}:{k[1]}", v) for k, v in Counter((r["task"], r["failure_mode"]) for r in dev_eval_pairs).items()
                )),
            },
            "dev_eval_pairs": dev_eval_pairs,
            "dev_prompt_equivalence": r11_cohort["dev_prompt_equivalence"],
        }
        write_json(payload / "inputs/dev_eval_cohort.json", dev_eval_cohort)

        train_lengths = [l for l in lengths if l["split"] == "train"]
        dev_lengths = [l for l in lengths if l["split"] == "dev"]
        dataset_summary = {
            "schema_version": 1,
            "kind": "round2_merged_reviewed_dataset_summary",
            "round1_reviewed": r1_fp,
            "round2_import_receipt": {
                "n_reviewers": r2_import_receipt["n_reviewers"],
                "n_decisions": r2_import_receipt["n_decisions"],
                "rows_by_variant": r2_import_receipt["rows_by_variant"],
                "training_acceptance": r2_import_receipt["training_acceptance"],
            },
            "merged_reviewed": fingerprint(merged_path),
            "rows": data_receipt["rows"],
            "expected_train_pairs_seen": round(train_cfg.epochs * data_receipt["rows"]["train"]),
            "expected_optimizer_steps": (round(train_cfg.epochs * data_receipt["rows"]["train"])
                                         + train_cfg.gradient_accumulation_steps - 1) // train_cfg.gradient_accumulation_steps,
            "token_audit": {
                "max_length_budget": train_cfg.max_length,
                "train_min_total_tokens": min(max(l["chosen_total_tokens"], l["rejected_total_tokens"]) for l in train_lengths),
                "train_max_total_tokens": max(max(l["chosen_total_tokens"], l["rejected_total_tokens"]) for l in train_lengths),
                "dev_min_total_tokens": min(max(l["chosen_total_tokens"], l["rejected_total_tokens"]) for l in dev_lengths),
                "dev_max_total_tokens": max(max(l["chosen_total_tokens"], l["rejected_total_tokens"]) for l in dev_lengths),
                "max_prompt_tokens": max(l["prompt_tokens"] for l in lengths),
                "max_chosen_tokens": max(l["chosen_tokens"] for l in lengths),
                "max_rejected_tokens": max(l["rejected_tokens"] for l in lengths),
                "qualification_probe_train_indices": probe_indices,
            },
            "check_training_status": check_report["status"],
        }
        write_json(payload / "inputs/dataset_summary.json", dataset_summary)

        plan = {
            "schema_version": 1,
            "kind": "round2_reviewed_dpo_train_and_dev_eval",
            "status": "ready_for_round2_dpo_train_and_dev_eval",
            "variant": "main",
            "training_config": "source/" + TRAIN_CONFIG,
            "inference_config": "source/" + INFERENCE_CONFIG,
            "reviewed_data": "inputs/reviewed-data",
            "reviewed_rows": data_receipt["rows"],
            "adapter_id": "main-" + output.name,
            "dataset_manifest": "inputs/dataset_manifest.json",
            "dev_eval_cohort": "inputs/dev_eval_cohort.json",
            "dev_eval_counts": dev_eval_cohort["counts"],
            "expected_optimizer_steps": dataset_summary["expected_optimizer_steps"],
            "expected_train_pairs_seen": dataset_summary["expected_train_pairs_seen"],
            "context_tokens": CONTEXT_TOKENS,
            "reserved_output_tokens": RESERVED_OUTPUT_TOKENS,
            "test_data_used": False,
            "stages": [
                "kernel (49k fused SDPA probe)",
                "qualification (reviewed CUDA QLoRA probe on worst-case train shapes + 8 dev)",
                "training (fresh-from-base QLoRA DPO: 32 train x 3 epochs = 96 exposures, 24 optimizer steps)",
                "dev-control (24 unique fitting dev prompts, Round-2 adapter disabled)",
                "dev-after (24 unique fitting dev prompts, Round-2 adapter enabled)",
            ],
        }
        write_json(payload / "plan.json", plan)

        transfer_manifest = {
            "schema_version": 1,
            "kind": "round2_reviewed_dpo_train_and_dev_eval",
            "test_data_used": False,
            "source_manifest": fingerprint(payload / "source.json"),
            "plan": fingerprint(payload / "plan.json"),
            "dataset_summary": fingerprint(payload / "inputs/dataset_summary.json"),
            "dev_eval_cohort": fingerprint(payload / "inputs/dev_eval_cohort.json"),
            "reviewed_data_manifest": fingerprint(payload / "inputs/reviewed-data/training_manifest.json"),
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
            raise ValueError("Round-2 train output directory appeared during packaging")
        os.rename(temporary, output)
        return {
            **verified,
            "output_dir": str(output),
            "archive_path": str(output / archive.name),
            "dataset_summary": dataset_summary,
        }
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--bt-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--r1-reviewed", type=Path, required=True)
    parser.add_argument("--r1-training-manifest", type=Path, required=True)
    parser.add_argument("--r2-packet-dir", type=Path, required=True)
    parser.add_argument("--r2-decisions-dir", type=Path, required=True)
    parser.add_argument("--r11-cohort", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = package_round2_train(
            root=args.root,
            manifest_path=args.manifest,
            bt_dir=args.bt_dir,
            tokenizer_dir=args.tokenizer_dir,
            r1_reviewed_path=args.r1_reviewed,
            r1_training_manifest_path=args.r1_training_manifest,
            r2_packet_dir=args.r2_packet_dir,
            r2_decisions_dir=args.r2_decisions_dir,
            r11_cohort_path=args.r11_cohort,
            output_dir=args.output_dir,
        )
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"Round-2 train packaging error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "status": report["status"],
        "sha256sum_files": report["sha256sum_files"],
        "reviewed_rows": report["reviewed_rows"],
        "dev_eval_unique_prompts": report["dev_eval_unique_prompts"],
        "archive_path": report["archive_path"],
    }, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
