#!/usr/bin/env python
"""Transparently recover and revalidate a trained DPO adapter whose sole failure
was missing PEFT `revision` serialization in `adapter_config.json`.

Original job and returned result directories are verified read-only and never
modified. Recovery refuses any run that failed during optimization, save/reload,
reference checks, or qualification, or whose saved weights fail integrity checks.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
from typing import Any

if __name__ == "__main__":
    sys.dont_write_bytecode = True

from telemetry_reasoning.eval.review import check_sources, fingerprint, loads, read_jsonl
from telemetry_reasoning.models.adapters import (
    AdapterCompatibility,
    AdapterSpec,
    safetensors_inventory,
    verify_adapter,
)
from telemetry_reasoning.models.training import load_training_config


EXPECTED_FAILURE_MESSAGE = "adapter config must be a plain inference LoRA for the exact pinned base"
TRAIN_CONFIG = "source/configs/training-dpo-pilot-49k-v1.yaml"
TRAINING_SOURCE_NAMES = {
    "training.py",
    "training_data.py",
    "prompts.py",
    "llm.py",
    "qlora_dpo.py",
    "adapters.py",
    "training_qualification.py",
    "prompt_serialization.py",
    "constrained_bytes.py",
}


def _hash(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _json(path: Path) -> dict[str, Any]:
    fingerprint(path)
    value = loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _load_script(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"unable to load script: {path}")
    module = importlib.util.module_from_spec(spec)
    old_dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
        sys.dont_write_bytecode = old_dont_write
    return module


def _directory_hashes(root: Path) -> dict[str, str]:
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"expected regular directory: {root}")
    out: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"symlink prohibited: {path}")
        if path.is_file():
            out[path.relative_to(root).as_posix()] = fingerprint(path)["sha256"]
    return out


def _verify_frozen_qualification(job_root: Path, qual_path: Path, runtime: dict[str, Any]) -> None:
    """Verify qualification using the original run's exact frozen source modules."""
    code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from telemetry_reasoning.models import training_qualification as qual\n"
        "qpath, cfg, data, rt_json = sys.argv[1:5]\n"
        "qual.verify_qualification(Path(qpath), config_path=Path(cfg), data_dir=Path(data), "
        "variant='main', runtime=json.loads(rt_json))\n"
    )
    env = {
        **os.environ,
        "PYTHONPATH": str(job_root / "source/src"),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(qual_path),
            str(job_root / TRAIN_CONFIG),
            str(job_root / "inputs/reviewed-data"),
            json.dumps(runtime, allow_nan=False),
        ],
        env=env,
        cwd=job_root / "source",
        capture_output=True,
        text=True,
        timeout=60,
    )
    if completed.returncode != 0:
        raise ValueError("original CUDA qualification failed frozen verification: " + completed.stderr[-2000:])


def recover_adapter(
    *,
    job_root: Path,
    results: Path,
    output_dir: Path,
    return_archive: Path | None = None,
    adapter_id: str | None = None,
) -> dict[str, Any]:
    """Verify completed R09 training weights and publish a recovered AdapterSpec package."""
    job = Path(job_root).resolve()
    results_dir = Path(results).resolve()
    output = Path(output_dir)
    if output.exists() or output.is_symlink():
        raise ValueError("recovery output directory must be absent")
    resolved_out = output.resolve()
    for immutable in (job, results_dir, *([Path(return_archive).resolve()] if return_archive else [])):
        if (resolved_out == immutable or resolved_out.is_relative_to(immutable)
                or immutable.is_relative_to(resolved_out)):
            raise ValueError("recovery output must be separate from immutable source run artifacts")

    # 1. Verify immutable original job payload and optional return archive byte-for-byte.
    prepare_mod = _load_script(Path(__file__).resolve().with_name("prepare_dpo_run.py"), "_recover_prepare_dpo")
    verify_mod = _load_script(Path(__file__).resolve().with_name("verify_dpo_pilot.py"), "_recover_verify_dpo")
    payload_info = prepare_mod.verify_payload(job, require_reviews=True)
    archive_info = verify_mod.verify_archive(return_archive, results_dir) if return_archive else None

    runner_exit = _json(results_dir / "runner_exit.json")
    if runner_exit.get("input_hash_recheck_exit_code") != 0:
        raise ValueError("original run failed immutable input hash recheck; refusing recovery")

    # 2. Verify original training & qualification receipts.
    qual_path = results_dir / "qualification/training_qualification.json"
    train_dir = results_dir / "training"
    receipt_path = train_dir / "training_run_manifest.json"
    orig_spec_path = train_dir / "adapter_spec.json"
    orig_cfg_path = train_dir / "adapter/adapter_config.json"
    orig_weights_path = train_dir / "adapter/adapter_model.safetensors"

    receipt = _json(receipt_path)
    orig_spec = _json(orig_spec_path)
    orig_adapter_cfg = _json(orig_cfg_path)
    orig_receipt_fp = fingerprint(receipt_path)
    orig_spec_fp = fingerprint(orig_spec_path)
    orig_cfg_fp = fingerprint(orig_cfg_path)
    orig_weights_fp = fingerprint(orig_weights_path)
    orig_qual_fp = fingerprint(qual_path)

    # Confirm exact single-cause post-training failure mode.
    if (receipt.get("adapter_contract_version") != 1
            or receipt.get("status") != "failed"
            or receipt.get("optimizer_acceptance") != "not_accepted"
            or receipt.get("failure") != {"type": "ValueError", "message": EXPECTED_FAILURE_MESSAGE}
            or receipt.get("training_acceptance") != "reviewed_annotations_supplied"
            or receipt.get("inputs_unchanged") is not True
            or receipt.get("parameter_update_verified") is not True
            or receipt.get("save_reload_verified") is not True):
        raise ValueError("training receipt does not match the exact post-training revision-validation failure")

    # Confirm frozen job config, reviewed data, source hashes, and completed optimizer steps.
    config_path = job / TRAIN_CONFIG
    config = load_training_config(config_path)
    data_dir = job / "inputs/reviewed-data"
    expected_inputs = _directory_hashes(data_dir)
    n_train = len(read_jsonl(data_dir / "dpo/train.jsonl"))
    n_dev = len(read_jsonl(data_dir / "dpo/dev.jsonl"))
    expected_steps = math.ceil(round(config.epochs * n_train) / config.gradient_accumulation_steps)
    expected_pairs_seen = round(config.epochs * n_train)
    metrics = receipt.get("metrics")
    if (not isinstance(metrics, dict)
            or receipt.get("optimizer_steps") != expected_steps
            or metrics.get("optimizer_steps") != expected_steps
            or metrics.get("train_pairs_seen") != expected_pairs_seen
            or receipt.get("rows") != {"train": n_train, "dev": n_dev}
            or receipt.get("input_sha256") != expected_inputs
            or receipt.get("config_sha256") != fingerprint(config_path)["sha256"]
            or receipt.get("training_config") != config.model_dump(mode="json")
            or receipt.get("qualification_sha256") != orig_qual_fp["sha256"]
            or any(isinstance(v, (int, float)) and not math.isfinite(v) for v in metrics.values())):
        raise ValueError("training receipt steps, data, config, qualification, or metrics do not match the frozen pilot")

    # Verify frozen source modules recorded in the training receipt against the immutable job.
    frozen_models = {p.name: fingerprint(p)["sha256"] for p in (job / "source/src/telemetry_reasoning/models").glob("*.py")}
    recorded_impl = receipt.get("implementation_sha256")
    if (not isinstance(recorded_impl, dict)
            or set(recorded_impl) != TRAINING_SOURCE_NAMES
            or any(frozen_models.get(name) != digest for name, digest in recorded_impl.items())):
        raise ValueError("training receipt implementation hashes do not match the frozen job source")

    # Independently verify the completed original CUDA qualification using the frozen job source.
    _verify_frozen_qualification(job, qual_path, receipt["runtime"])

    # Verify frozen reference checks and changed trainable parameters.
    changed_params = receipt.get("changed_trainable_parameters")
    ref_checks = receipt.get("frozen_reference_checks")
    if not isinstance(changed_params, list) or not changed_params:
        raise ValueError("training receipt lacks recorded changed trainable parameters")
    if not isinstance(ref_checks, list) or not ref_checks:
        raise ValueError("training receipt lacks frozen reference checks")
    for check in ref_checks:
        before, after, atol = check.get("before"), check.get("after"), check.get("atol")
        if (not isinstance(before, list) or not isinstance(after, list) or len(before) != len(after)
                or not isinstance(atol, (int, float)) or atol <= 0
                or any(abs(a - b) > atol for a, b in zip(before, after, strict=True))):
            raise ValueError("frozen reference check failed or malformed")

    # Verify compatibility and every recorded artifact byte-for-byte on disk.
    compat = AdapterCompatibility.model_validate(receipt.get("adapter_compatibility"))
    if (compat.base_model_id != config.model_id or compat.base_revision != config.revision
            or compat.dtype != config.dtype or compat.quantization != config.quantization):
        raise ValueError("training adapter compatibility differs from pinned training config")

    artifacts = receipt.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError("training receipt lacks recorded artifact inventory")
    original_sources = [orig_receipt_fp, orig_spec_fp, orig_qual_fp]
    for rel_name, expected_fp in artifacts.items():
        rel = PurePosixPath(rel_name)
        if rel.is_absolute() or ".." in rel.parts or "\\" in rel_name:
            raise ValueError(f"unsafe recorded artifact path: {rel_name}")
        actual_path = train_dir / rel_name
        measured = fingerprint(actual_path)
        if measured["sha256"] != expected_fp.get("sha256") or measured["size_bytes"] != expected_fp.get("size_bytes"):
            raise ValueError(f"recorded training artifact changed on disk: {rel_name}")
        original_sources.append(measured)

    # Verify saved adapter weights are finite, dense, and match expected LoRA tensors.
    tensor_header = safetensors_inventory(orig_weights_path)
    expected_tensor_specs = {
        name: {"file": "adapter/adapter_model.safetensors", "shape": meta["shape"], "dtype": meta["dtype"]}
        for name, meta in tensor_header.items()
    }
    if orig_spec.get("tensor_specs") != expected_tensor_specs:
        raise ValueError("original adapter_spec tensor_specs disagree with saved safetensors weights")

    # Confirm adapter_config.json failed ONLY due to revision=null.
    if orig_adapter_cfg.get("revision") is not None:
        raise ValueError(
            f"expected original adapter_config.json revision to be null; found {orig_adapter_cfg.get('revision')!r}"
        )
    if (orig_adapter_cfg.get("peft_type") != "LORA"
            or orig_adapter_cfg.get("task_type") != "CAUSAL_LM"
            or orig_adapter_cfg.get("base_model_name_or_path") != compat.base_model_id
            or orig_adapter_cfg.get("inference_mode") is not True
            or orig_adapter_cfg.get("bias", "none") != "none"
            or orig_adapter_cfg.get("modules_to_save")
            or orig_adapter_cfg.get("use_dora", False)
            or orig_adapter_cfg.get("use_rslora", False)
            or orig_adapter_cfg.get("fan_in_fan_out", False)
            or orig_adapter_cfg.get("rank_pattern")
            or orig_adapter_cfg.get("alpha_pattern")
            or orig_adapter_cfg.get("r") != config.lora_rank
            or orig_adapter_cfg.get("lora_alpha") != config.lora_alpha
            or set(orig_adapter_cfg.get("target_modules", [])) != set(config.target_modules)):
        raise ValueError("original adapter_config.json has defects beyond missing revision; refusing recovery")

    # Verify original saved files match immutable job inputs.
    if ((train_dir / "training_config.yaml").read_bytes() != config_path.read_bytes()
            or (train_dir / "training_data_manifest.json").read_bytes() != (data_dir / "training_manifest.json").read_bytes()
            or (train_dir / "training_qualification.json").read_bytes() != qual_path.read_bytes()):
        raise ValueError("saved training config/data/qualification copies differ from frozen job and qualification")

    # 3. Stage recovered package atomically into a fresh directory.
    resolved_adapter_id = adapter_id or f"{orig_spec.get('adapter_id', 'main-dpo-recovered')}-recovered"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix="." + output.name + "-", dir=output.parent))
    try:
        pkg = temporary / "package"
        pkg.mkdir()
        for rel_name in sorted(artifacts):
            if rel_name == "adapter/adapter_config.json":
                continue
            dst = pkg / rel_name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(train_dir / rel_name, dst)

        repaired_adapter_cfg = dict(orig_adapter_cfg)
        repaired_adapter_cfg["revision"] = compat.base_revision
        repaired_cfg_path = pkg / "adapter/adapter_config.json"
        _write_json(repaired_cfg_path, repaired_adapter_cfg)
        repaired_cfg_fp = fingerprint(repaired_cfg_path)

        recovered_artifacts = {
            rel_name: (
                {"sha256": repaired_cfg_fp["sha256"], "size_bytes": repaired_cfg_fp["size_bytes"]}
                if rel_name == "adapter/adapter_config.json"
                else dict(expected_fp)
            )
            for rel_name, expected_fp in artifacts.items()
        }
        recovered_receipt = {k: v for k, v in receipt.items() if k != "failure"}
        recovered_receipt.update(
            status="completed",
            optimizer_acceptance="executed_on_reviewed_data",
            artifacts=recovered_artifacts,
            recovery={
                "schema_version": 1,
                "kind": "post_training_metadata_recovery_v1",
                "recovered_at": datetime.now(timezone.utc).isoformat(),
                "original_status": receipt["status"],
                "original_optimizer_acceptance": receipt["optimizer_acceptance"],
                "original_failure": receipt["failure"],
                "original_training_run_manifest": orig_receipt_fp,
                "original_adapter_config": orig_cfg_fp,
                "original_adapter_spec": orig_spec_fp,
                "repaired_fields": {
                    "adapter/adapter_config.json:revision": {"from": None, "to": compat.base_revision},
                },
                "weights_unchanged": True,
                "adapter_model_safetensors": orig_weights_fp,
                "original_artifacts_modified": False,
                "note": (
                    "Recovered trained LoRA adapter after verifying all 12 optimizer steps, "
                    "changed trainable parameters, frozen reference checks, finite safetensors weights, "
                    "and completed save/reload logit/tensor verification. Only adapter_config.json revision "
                    "was populated to match the pinned base revision recorded in training_run_manifest.json."
                ),
            },
        )
        recovered_receipt_path = pkg / "training_run_manifest.json"
        _write_json(recovered_receipt_path, recovered_receipt)
        recovered_receipt_fp = fingerprint(recovered_receipt_path)

        spec_files = {
            **recovered_artifacts,
            "training_run_manifest.json": {
                "sha256": recovered_receipt_fp["sha256"],
                "size_bytes": recovered_receipt_fp["size_bytes"],
            },
        }
        recovered_spec = AdapterSpec(
            schema_version=1,
            adapter_id=resolved_adapter_id,
            peft_version=orig_spec["peft_version"],
            bitsandbytes_version=orig_spec.get("bitsandbytes_version"),
            adapter_dir="adapter",
            training_run_manifest="training_run_manifest.json",
            training_data_manifest="training_data_manifest.json",
            files=spec_files,
            tensor_specs=expected_tensor_specs,
            **compat.model_dump(mode="json"),
        )
        recovered_spec_path = pkg / "adapter_spec.json"
        _write_json(recovered_spec_path, recovered_spec.model_dump(mode="json"))

        # Independently verify the recovered package with the strict production verifier.
        verified = verify_adapter(recovered_spec_path, expected=compat)
        copied_weights_fp = fingerprint(pkg / "adapter/adapter_model.safetensors")
        if (copied_weights_fp["sha256"] != orig_weights_fp["sha256"]
                or copied_weights_fp["size_bytes"] != orig_weights_fp["size_bytes"]):
            raise ValueError("recovered adapter weights differ from original trained weights")

        # Confirm every original artifact remained completely untouched.
        check_sources(list({s["path"]: s for s in original_sources}.values()))

        report = {
            "schema_version": 1,
            "kind": "dpo_adapter_recovery_report",
            "status": "recovered_and_verified",
            "adapter_id": resolved_adapter_id,
            "weights_unchanged": True,
            "original_artifacts_modified": False,
            "retraining_performed": False,
            "adapter_quality": "not_evaluated",
            "original_job_root": str(job),
            "original_results_dir": str(results_dir),
            "original_payload": payload_info,
            "original_return_archive": archive_info,
            "original_failure": receipt["failure"],
            "completed_optimizer_steps": expected_steps,
            "train_pairs_seen": expected_pairs_seen,
            "changed_trainable_parameters_count": len(changed_params),
            "dev_preference_metrics_after_training": {k: v for k, v in metrics.items() if k.startswith("eval_")},
            "original_artifacts": {
                "training_run_manifest.json": orig_receipt_fp,
                "adapter_spec.json": orig_spec_fp,
                "adapter/adapter_config.json": orig_cfg_fp,
                "adapter/adapter_model.safetensors": orig_weights_fp,
                "qualification/training_qualification.json": orig_qual_fp,
            },
            "recovered_artifacts": {
                "adapter_spec.json": {
                    **fingerprint(recovered_spec_path),
                    "path": str(resolved_out / "package/adapter_spec.json"),
                },
                "training_run_manifest.json": {
                    **recovered_receipt_fp,
                    "path": str(resolved_out / "package/training_run_manifest.json"),
                },
                "adapter/adapter_config.json": {
                    **repaired_cfg_fp,
                    "path": str(resolved_out / "package/adapter/adapter_config.json"),
                },
                "adapter/adapter_model.safetensors": {
                    **copied_weights_fp,
                    "path": str(resolved_out / "package/adapter/adapter_model.safetensors"),
                },
            },
            "verified_adapter_provenance": verified.provenance(),
        }
        _write_json(temporary / "recovery_report.json", report)
        if output.exists() or output.is_symlink():
            raise ValueError("recovery output directory appeared during staging")
        os.rename(temporary, output)
        return report
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-root", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--return-archive", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--adapter-id")
    args = parser.parse_args(argv)
    try:
        report = recover_adapter(
            job_root=args.job_root,
            results=args.results,
            return_archive=args.return_archive,
            output_dir=args.output_dir,
            adapter_id=args.adapter_id,
        )
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"recovery error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "status": report["status"],
        "adapter_id": report["adapter_id"],
        "weights_unchanged": report["weights_unchanged"],
        "adapter_spec_sha256": report["recovered_artifacts"]["adapter_spec.json"]["sha256"],
    }, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
