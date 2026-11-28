#!/usr/bin/env python
"""Package verified Step-A RPO diagnostic transfer (R13) on the exact R12 32-train + 8-dev dataset.

Strict guarantees:
  - Reuses the exact verified R12 reviewed-data export (32 unique train + 8 unique dev preferences),
    dataset_manifest.json, locked Llama-3.1 tokenizer, and 24 unique fitting dev BTs byte-for-byte
    for a controlled objective ablation (zero data drift, zero test data).
  - Audits all 40 complete token sequences <= 49,152 with the exact byte-locked tokenizer under
    configs/training-rpo-step-a-49k-v1.yaml (length-normalized DPO + NLL anchor + structured
    header weighting + cosine LR schedule).
  - Stages exact working-tree source snapshot, SHA256SUMS, compressed transfer tarball + .sha256,
    and runs fresh-extraction self-verification before atomic publication.
"""
from __future__ import annotations

import argparse
import json
import math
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

from telemetry_reasoning.eval.review import check_sources, loads
from telemetry_reasoning.experiments import load_cpu_tokenizer
from telemetry_reasoning.models.llm import load_llm_config
from telemetry_reasoning.models.prompts import build_prompt
from telemetry_reasoning.models.training import check_training, load_training_config
from telemetry_reasoning.models.training_data import _split_index, verify_training_data
from telemetry_reasoning.models.training_qualification import _probe_shapes, audit_complete_sequences
from telemetry_reasoning.schemas import PairedBehaviorTree


TRAIN_CONFIG = "configs/training-rpo-step-a-49k-v1.yaml"
INFERENCE_CONFIG = "configs/llm-dpo-pilot-49k-v1.yaml"
TOKENIZER_LOCK = "configs/tokenizer-llama31.json"
TASKS = ("pick_up_object", "transport_object")
CONTEXT_TOKENS = 49152
RESERVED_OUTPUT_TOKENS = 2048

REQUIRED_SOURCE = (
    TRAIN_CONFIG,
    INFERENCE_CONFIG,
    TOKENIZER_LOCK,
    "scripts/run_rpo_step_a.sh",
    "scripts/execute_rpo_step_a.py",
    "scripts/prepare_rpo_step_a.py",
    "scripts/verify_rpo_step_a.py",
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


def _copy_tree(src_dir: Path, dst_dir: Path, originals: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    src_dir = Path(src_dir)
    if src_dir.is_symlink() or not src_dir.is_dir():
        raise ValueError(f"input directory must be a real directory: {src_dir}")
    copied: dict[str, dict[str, Any]] = {}
    for path in sorted(src_dir.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"symlink prohibited in input tree: {path}")
        if path.is_file():
            rel = path.relative_to(src_dir).as_posix()
            _relative(rel)
            _copy(path, dst_dir / rel, originals)
            copied[rel] = fingerprint(dst_dir / rel)
    return copied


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
            or llm_cfg.prompt_serialization != "telemetry_columnar_v1"
            or train_cfg.sft_loss_weight <= 0.0
            or not train_cfg.length_normalize_dpo
            or train_cfg.prefix_tokens <= 0
            or train_cfg.prefix_weight_multiplier <= 1.0):
        raise ValueError("Step-A RPO training config and inference config do not align or lack RPO/header settings")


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
        raise ValueError("Step-A RPO payload files differ from SHA256SUMS inventory")
    for name, digest_hex in expected.items():
        if actual[name]["sha256"] != digest_hex:
            raise ValueError(f"Step-A RPO payload file hash mismatch: {name}")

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
            or transfer.get("kind") != "rpo_step_a_train_and_dev_eval"
            or transfer.get("test_data_used") is not False
            or transfer.get("source_manifest") != fingerprint(root / "source.json")
            or transfer.get("plan") != fingerprint(root / "plan.json")
            or transfer.get("dev_eval_cohort") != fingerprint(root / "inputs/dev_eval_cohort.json")
            or transfer.get("dataset_summary") != fingerprint(root / "inputs/dataset_summary.json")
            or plan.get("status") != "ready_for_rpo_step_a_train_and_dev_eval"
            or cohort.get("dataset_manifest_sha256") != fingerprint(root / "inputs/dataset_manifest.json")["sha256"]
            or cohort.get("test_data_used") is not False
            or cohort.get("synthetic") is not False
            or (root / "run_rpo_step_a.sh").read_bytes() != (root / "source/scripts/run_rpo_step_a.sh").read_bytes()):
        raise ValueError("portable Step-A RPO plan/source/runner/manifest contract differs")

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
        "status": "verified_portable_rpo_step_a_payload",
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
    with tempfile.TemporaryDirectory(prefix="cmsc723-rpo-step-a-verify-") as temporary:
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


def package_rpo_step_a(
    *,
    root: Path,
    r12_job_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    root = Path(root).resolve()
    r12_root = Path(r12_job_root).resolve()
    output = Path(output_dir)
    if output.exists() or output.is_symlink():
        raise ValueError("Step-A RPO output directory must be absent")
    if not re.fullmatch(r"dpo-rpo-step-a-[0-9]{8}-r[0-9]+", output.name):
        raise ValueError("use a fresh dpo-rpo-step-a-YYYYMMDD-rN output directory")
    output = output.resolve()

    names = _source_names(root)
    missing_source = [name for name in REQUIRED_SOURCE if name not in names]
    if missing_source:
        raise ValueError(f"required Step-A RPO source/config/runner files are missing: {missing_source}")

    _check_config_alignment(root / TRAIN_CONFIG, root / INFERENCE_CONFIG)
    train_cfg = load_training_config(root / TRAIN_CONFIG)

    # Independently verify R12's reviewed-data export before copying byte-for-byte.
    r12_data_dir = r12_root / "inputs/reviewed-data"
    r12_data_receipt = verify_training_data(r12_data_dir, check_inputs=False)
    if (r12_data_receipt.get("training_acceptance") != "reviewed_annotations_supplied"
            or r12_data_receipt.get("preference_mode") != "human_reviewed"
            or r12_data_receipt.get("excluded_splits") != ["test"]
            or r12_data_receipt.get("rows") != {"train": 32, "dev": 8}):
        raise ValueError(f"R12 reviewed-data export failed verification or row check: {r12_data_receipt.get('rows')}")

    r12_manifest_path = _file(r12_root / "inputs/dataset_manifest.json")
    dataset = loads(r12_manifest_path.read_bytes())
    if dataset.get("synthetic") is True or dataset.get("release_status") != "certified":
        raise ValueError("Step-A RPO requires the certified non-synthetic dataset manifest")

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
        _copy(root / "scripts/run_rpo_step_a.sh", payload / "run_rpo_step_a.sh")

        # Copy exact R12 immutable inputs (dataset manifest, tokenizer, reviewed-data, dev-eval BTs & cohort).
        _copy(r12_manifest_path, payload / "inputs/dataset_manifest.json", originals)
        _copy_tree(r12_root / "inputs/tokenizer", payload / "inputs/tokenizer", originals)
        _copy_tree(r12_data_dir, payload / "inputs/reviewed-data", originals)
        _copy_tree(r12_root / "inputs/dev-eval", payload / "inputs/dev-eval", originals)
        _copy(r12_root / "inputs/dev_eval_cohort.json", payload / "inputs/dev_eval_cohort.json", originals)

        # Verify byte-locked tokenizer and full CPU check_training on the portable payload.
        expected_lock = loads(_file(root / TOKENIZER_LOCK).read_bytes())
        tok, verified_lock = load_cpu_tokenizer(payload / "inputs/tokenizer")
        if verified_lock != expected_lock:
            raise ValueError("copied tokenizer failed lock verification")
        tok.pad_token = tok.eos_token

        data_receipt = verify_training_data(payload / "inputs/reviewed-data", check_inputs=False)
        check_report, chosen_rows = check_training(
            payload / "inputs/reviewed-data",
            payload / "source" / TRAIN_CONFIG,
            "main",
            payload / "results/training",
            tokenizer_dir=payload / "inputs/tokenizer",
        )
        sequences, lengths = audit_complete_sequences(chosen_rows, tok, train_cfg.max_length)
        probe_indices = _probe_shapes(sequences)

        dev_eval_cohort = loads((payload / "inputs/dev_eval_cohort.json").read_bytes())
        r12_summary = loads(_file(r12_root / "inputs/dataset_summary.json").read_bytes())

        train_lengths = [l for l in lengths if l["split"] == "train"]
        dev_lengths = [l for l in lengths if l["split"] == "dev"]
        expected_pairs_seen = round(train_cfg.epochs * data_receipt["rows"]["train"])
        expected_steps = math.ceil(expected_pairs_seen / train_cfg.gradient_accumulation_steps)
        dataset_summary = {
            "schema_version": 1,
            "kind": "rpo_step_a_controlled_ablation_dataset_summary",
            "source_r12_job_name": r12_root.name,
            "source_r12_training_data_manifest": fingerprint(r12_data_dir / "training_manifest.json"),
            "source_r12_merged_reviewed": r12_summary.get("merged_reviewed"),
            "rows": data_receipt["rows"],
            "expected_train_pairs_seen": expected_pairs_seen,
            "expected_optimizer_steps": expected_steps,
            "objective_configuration": {
                "beta": train_cfg.beta,
                "sft_loss_weight": train_cfg.sft_loss_weight,
                "length_normalize_dpo": train_cfg.length_normalize_dpo,
                "prefix_tokens": train_cfg.prefix_tokens,
                "prefix_weight_multiplier": train_cfg.prefix_weight_multiplier,
                "learning_rate": train_cfg.learning_rate,
                "lr_schedule": train_cfg.lr_schedule,
                "warmup_steps": train_cfg.warmup_steps,
            },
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
            "kind": "rpo_step_a_train_and_dev_eval",
            "status": "ready_for_rpo_step_a_train_and_dev_eval",
            "variant": "main",
            "training_config": "source/" + TRAIN_CONFIG,
            "inference_config": "source/" + INFERENCE_CONFIG,
            "reviewed_data": "inputs/reviewed-data",
            "reviewed_rows": data_receipt["rows"],
            "adapter_id": "main-" + output.name,
            "dataset_manifest": "inputs/dataset_manifest.json",
            "dev_eval_cohort": "inputs/dev_eval_cohort.json",
            "dev_eval_counts": dev_eval_cohort["counts"],
            "expected_optimizer_steps": expected_steps,
            "expected_train_pairs_seen": expected_pairs_seen,
            "context_tokens": CONTEXT_TOKENS,
            "reserved_output_tokens": RESERVED_OUTPUT_TOKENS,
            "test_data_used": False,
            "stages": [
                "kernel (49k fused SDPA probe)",
                "qualification (reviewed CUDA QLoRA RPO probe on worst-case train shapes + 8 dev)",
                "training (fresh-from-base QLoRA RPO: length-normalized DPO + NLL anchor + 21-tok x8 header weighting + cosine LR; 32 train x 3 epochs = 96 exposures, 24 steps)",
                "dev-control (24 unique fitting dev prompts, Step-A adapter disabled)",
                "dev-after (24 unique fitting dev prompts, Step-A adapter enabled)",
            ],
        }
        write_json(payload / "plan.json", plan)

        transfer_manifest = {
            "schema_version": 1,
            "kind": "rpo_step_a_train_and_dev_eval",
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
            raise ValueError("Step-A RPO output directory appeared during packaging")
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
    parser.add_argument("--r12-job-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = package_rpo_step_a(
            root=args.root,
            r12_job_root=args.r12_job_root,
            output_dir=args.output_dir,
        )
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"Step-A RPO packaging error: {exc}", file=sys.stderr)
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
