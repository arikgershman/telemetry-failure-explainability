#!/usr/bin/env python
"""Package a verified, inference-only DPO adapter evaluation transfer for GPU execution.

Consumes an immutable original pilot job (for fixed dev BTs, cohort, and dataset
manifest) plus a verified trained/recovered adapter package, freezes the current
working-tree source, and independently extracts and verifies the output tarball.
No retraining, weight download, or GPU execution occurs here.
"""
from __future__ import annotations

import argparse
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
from telemetry_reasoning.models.training_data import _split_index
from telemetry_reasoning.schemas import PairedBehaviorTree


INFERENCE_CONFIG = "configs/llm-dpo-pilot-49k-v1.yaml"
TOKENIZER_LOCK = "configs/tokenizer-llama31.json"
REQUIRED_SOURCE = (
    INFERENCE_CONFIG,
    TOKENIZER_LOCK,
    "scripts/run_dpo_eval.sh",
    "scripts/execute_dpo_eval.py",
    "scripts/prepare_dpo_eval.py",
    "scripts/package_training_capacity.py",
    "scripts/verify_dpo_eval.py",
    "scripts/compare_dpo_pilot.py",
    "scripts/export_dpo_comparison_review.py",
    "scripts/render_review_ui.py",
    "scripts/run_llm.py",
    "scripts/probe_cuda_inference.py",
)
TASKS = ("pick_up_object", "transport_object")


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


def _validate_adapter_and_cohort(
    *,
    adapter_spec_path: Path,
    inference_config_path: Path,
    tokenizer_lock_path: Path,
    manifest_path: Path,
    cohort_path: Path,
    eval_bt_root: Path,
    template_dir: Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    cfg = load_llm_config(inference_config_path)
    if (cfg.quantization != "bnb_nf4_bf16_v1" or cfg.dtype != "bfloat16"
            or cfg.device != "cuda" or not cfg.local_files_only
            or cfg.prompt_serialization != "telemetry_columnar_v1"
            or cfg.decoding_constraint != "observed_json_v2"):
        raise ValueError("evaluation requires cache-only CUDA NF4/BF16 columnar observed_json_v2 inference config")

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

    verified = verify_adapter(adapter_spec_path, expected=spec.compatibility())

    dataset = loads(_file(manifest_path).read_bytes())
    split_index = _split_index(dataset)
    cohort = loads(_file(cohort_path).read_bytes())
    if (cohort.get("dataset_manifest_sha256") != fingerprint(manifest_path)["sha256"]
            or cohort.get("synthetic") is not False or cohort.get("test_data_used") is not False):
        raise ValueError("cohort must bind the exact non-synthetic dataset without test data")

    all_selected: dict[tuple[str, str], dict[str, Any]] = {}
    dev_by_task: dict[str, dict[str, dict[str, Any]]] = {}
    for row in cohort.get("pairs", []):
        key = (row.get("task"), row.get("pair_id"))
        original = split_index.get(key)
        if (key in all_selected or original is None or row.get("split") not in ("train", "dev")
                or row["split"] != original["split"]
                or str(row.get("initial_condition_id")) != str(original["initial_condition_id"])):
            raise ValueError("cohort contains duplicate, test, unknown, or reassigned splits")
        all_selected[key] = row
        if row["split"] == "dev":
            dev_by_task.setdefault(key[0], {})[key[1]] = row

    for row in verified.receipt["selected_records"]:
        key = (row["task"], row["pair_id"])
        declared = all_selected.get(key)
        if (declared is None or declared["split"] != row["split"]
                or declared["prompt_sha256"] != row["prompt_sha256"]
                or str(declared["initial_condition_id"]) != str(row["initial_condition_id"])):
            raise ValueError("adapter training receipt records drifted outside the frozen cohort")

    for task in TASKS:
        expected_pairs = dev_by_task.get(task, {})
        if not expected_pairs:
            raise ValueError(f"cohort lacks dev evaluation cases for {task}")
        bt_dir = eval_bt_root / task / "bt"
        if bt_dir.is_symlink() or not bt_dir.is_dir():
            raise ValueError(f"missing dev evaluation BT directory: {bt_dir}")
        bt_files = sorted(bt_dir.glob("pair_*_bt.json"))
        if {p.name for p in bt_files} != {f"pair_{pid}_bt.json" for pid in expected_pairs}:
            raise ValueError(f"dev evaluation BT file set differs from cohort for {task}")
        for bt_file in bt_files:
            tree = PairedBehaviorTree.model_validate_json(_file(bt_file).read_bytes())
            prompt = build_prompt(tree, "main", serialization=cfg.prompt_serialization, template_dir=template_dir)
            if prompt.prompt_sha256 != expected_pairs[tree.metadata.pair_id]["prompt_sha256"]:
                raise ValueError(f"dev BT prompt hash differs from cohort: {task}/{tree.metadata.pair_id}")

    return verified, cohort


def verify_payload(root: Path | str) -> dict[str, Any]:
    """Verify a portable inference-only DPO evaluation payload without external paths."""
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
    if (transfer.get("kind") != "trained_dpo_adapter_eval"
            or transfer.get("retraining_performed") is not False
            or transfer.get("test_data_used") is not False
            or transfer.get("plan") != fingerprint(root / "plan.json")
            or transfer.get("source_manifest") != fingerprint(root / "source.json")
            or transfer.get("adapter_spec") != fingerprint(root / "inputs/adapter/adapter_spec.json")
            or plan.get("status") != "ready_for_trained_dpo_adapter_eval"
            or plan.get("retraining_performed") is not False
            or plan.get("test_data_used") is not False
            or (root / "run_dpo_eval.sh").read_bytes() != (root / "source/scripts/run_dpo_eval.sh").read_bytes()):
        raise ValueError("portable plan/source/runner/adapter contract differs")

    verified, cohort = _validate_adapter_and_cohort(
        adapter_spec_path=root / "inputs/adapter/adapter_spec.json",
        inference_config_path=root / "source" / INFERENCE_CONFIG,
        tokenizer_lock_path=root / "source" / TOKENIZER_LOCK,
        manifest_path=root / "inputs/dataset_manifest.json",
        cohort_path=root / "inputs/cohort.json",
        eval_bt_root=root / "inputs/evaluation",
        template_dir=root / "source/configs/prompts",
    )
    return {
        "status": "verified_portable_eval_payload",
        "sha256sum_files": len(expected),
        "source_files_verified": len(source["files"]),
        "adapter_id": verified.spec.adapter_id,
        "adapter_spec_sha256": verified.spec_sha256,
        "adapter_weights_sha256": verified.spec.files["adapter/adapter_model.safetensors"].sha256,
        "dev_cases": cohort["counts"]["dev"],
        "retraining_performed": False,
        "test_data_used": False,
    }


def verify_transfer(archive_path: Path | str, expected_name: str) -> dict[str, Any]:
    _relative(expected_name)
    if len(PurePosixPath(expected_name).parts) != 1:
        raise ValueError("expected archive root must be one directory name")
    with tempfile.TemporaryDirectory(prefix="cmsc723-dpo-eval-verify-") as temporary:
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


def package_eval(
    *,
    root: Path,
    source_job_root: Path,
    recovered_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    root = Path(root).resolve()
    source_job = Path(source_job_root).resolve()
    recovered = Path(recovered_dir).resolve()
    output = Path(output_dir)
    if output.exists() or output.is_symlink():
        raise ValueError("eval output directory must be absent")
    if not re.fullmatch(r"dpo-eval-[0-9]{8}-r[0-9]+", output.name):
        raise ValueError("use a fresh dpo-eval-YYYYMMDD-rN output directory")
    output = output.resolve()

    names = _source_names(root)
    if any(name not in names for name in REQUIRED_SOURCE):
        missing = [name for name in REQUIRED_SOURCE if name not in names]
        raise ValueError(f"required DPO eval source/config/runner files are missing: {missing}")

    adapter_pkg = recovered / "package"
    adapter_spec_src = adapter_pkg / "adapter_spec.json"
    recovery_report_src = recovered / "recovery_report.json"
    verified_adapter, cohort = _validate_adapter_and_cohort(
        adapter_spec_path=adapter_spec_src,
        inference_config_path=root / INFERENCE_CONFIG,
        tokenizer_lock_path=root / TOKENIZER_LOCK,
        manifest_path=source_job / "inputs/dataset_manifest.json",
        cohort_path=source_job / "inputs/cohort.json",
        eval_bt_root=source_job / "inputs/evaluation",
        template_dir=root / "configs/prompts",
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
        _copy(root / "scripts/run_dpo_eval.sh", payload / "run_dpo_eval.sh")

        # Copy immutable evaluation inputs from the original R09 job.
        _copy(source_job / "inputs/dataset_manifest.json", payload / "inputs/dataset_manifest.json", originals)
        _copy(source_job / "inputs/cohort.json", payload / "inputs/cohort.json", originals)
        for task in TASKS:
            for bt_file in sorted((source_job / "inputs/evaluation" / task / "bt").glob("pair_*_bt.json")):
                _copy(bt_file, payload / "inputs/evaluation" / task / "bt" / bt_file.name, originals)

        # Copy verified adapter package files cleanly (explicit inventory only; never copies .DS_Store).
        for rel_name in sorted(verified_adapter.spec.files):
            _copy(adapter_pkg / rel_name, payload / "inputs/adapter" / rel_name, originals)
        _copy(adapter_spec_src, payload / "inputs/adapter/adapter_spec.json", originals)
        if recovery_report_src.is_file():
            _copy(recovery_report_src, payload / "inputs/recovery_report.json", originals)

        plan = {
            "schema_version": 1,
            "kind": "trained_dpo_adapter_eval",
            "status": "ready_for_trained_dpo_adapter_eval",
            "variant": "main",
            "inference_config": "source/" + INFERENCE_CONFIG,
            "adapter_spec": "inputs/adapter/adapter_spec.json",
            "adapter_id": verified_adapter.spec.adapter_id,
            "adapter_weights_sha256": verified_adapter.spec.files["adapter/adapter_model.safetensors"].sha256,
            "dataset_manifest": "inputs/dataset_manifest.json",
            "cohort": "inputs/cohort.json",
            "evaluation_root": "inputs/evaluation",
            "selected_counts": cohort["counts"],
            "context_tokens": 49152,
            "evaluation_split": "dev",
            "retraining_performed": False,
            "test_data_used": False,
            "arms": ["pretraining", "control (adapter_disabled)", "after (adapter_enabled)"],
            "comparison": "same fixed dev prompts, NF4 base pretraining vs adapter-disabled control vs adapter-enabled treatment",
            "quality_claim": "small exploratory pilot; no improvement is assumed before measurement and blinded review",
        }
        write_json(payload / "plan.json", plan)
        transfer_manifest = {
            "schema_version": 1,
            "kind": "trained_dpo_adapter_eval",
            "retraining_performed": False,
            "test_data_used": False,
            "source_manifest": fingerprint(payload / "source.json"),
            "plan": fingerprint(payload / "plan.json"),
            "adapter_spec": fingerprint(payload / "inputs/adapter/adapter_spec.json"),
            "adapter_provenance": verified_adapter.provenance(),
            "next_target_step": "49k fused SDPA probe, matched NF4 pretraining/disabled/enabled dev generation, paired comparison",
        }
        if (payload / "inputs/recovery_report.json").is_file():
            transfer_manifest["recovery_report"] = fingerprint(payload / "inputs/recovery_report.json")
        write_json(payload / "transfer_manifest.json", transfer_manifest)

        # Ensure no original file changed during staging.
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
            raise ValueError("eval output directory appeared during packaging")
        os.rename(temporary, output)
        return {**verified, "output_dir": str(output), "archive_path": str(output / archive.name)}
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--source-job-root", type=Path, required=True)
    parser.add_argument("--recovered-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = package_eval(
            root=args.root,
            source_job_root=args.source_job_root,
            recovered_dir=args.recovered_dir,
            output_dir=args.output_dir,
        )
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"eval packaging error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "status": report["status"],
        "adapter_id": report["adapter_id"],
        "sha256sum_files": report["sha256sum_files"],
        "archive_path": report["archive_path"],
    }, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
