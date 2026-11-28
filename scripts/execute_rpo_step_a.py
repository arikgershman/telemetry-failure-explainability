#!/usr/bin/env python
"""Execute Step-A diagnostic QLoRA RPO training and 24-case unique dev evaluation.

Runs 7 separate bounded subprocesses (fresh from base NF4 weights, zero test data):
  1. kernel: fresh 49k fused-only SDPA probe
  2. qualification: reviewed-data CUDA QLoRA RPO qualification on the exact R12 32 train + 8 dev export
  3. training: fresh-from-base QLoRA RPO optimization (length-normalized DPO + NLL anchor +
     structured-header weighting + cosine LR; 32 train x 3 epochs = 96 exposures, 24 optimizer updates)
     + save/reload + verify_adapter
  4-5. dev-control-{pick_up_object,transport_object}: pre-DPO base (Step-A adapter disabled)
       evaluation on all 24 unique fitting dev prompts
  6-7. dev-after-{pick_up_object,transport_object}: Step-A RPO (Step-A adapter enabled)
       evaluation on the exact same 24 unique fitting dev prompts
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

if __name__ == "__main__":
    sys.dont_write_bytecode = True  # Frozen source inventories must stay immutable.

from telemetry_reasoning.eval.review import fingerprint, loads, read_jsonl
from telemetry_reasoning.models.adapters import AdapterSpec, verify_adapter
from telemetry_reasoning.models.training import check_training, load_training_config
from telemetry_reasoning.models.training_qualification import _write


TASKS = ("pick_up_object", "transport_object")
TRAIN_CONFIG = "source/configs/training-rpo-step-a-49k-v1.yaml"
INFERENCE_CONFIG = "source/configs/llm-dpo-pilot-49k-v1.yaml"
EXPECTED_TRAIN_ROWS = 32
EXPECTED_DEV_ROWS = 8


def build_plan(job_root: Path | str, python: str = sys.executable) -> list[dict[str, Any]]:
    root = Path(job_root).resolve()
    results, scripts = root / "results", root / "source/scripts"
    common = [
        "--data-dir", str(root / "inputs/reviewed-data"),
        "--variant", "main",
        "--config", str(root / TRAIN_CONFIG),
        "--tokenizer-dir", str(root / "inputs/tokenizer"),
    ]
    plan: list[dict[str, Any]] = [
        {
            "name": "kernel",
            "timeout_seconds": 180,
            "allowed_exit_codes": [0],
            "argv": [
                str(python),
                str(scripts / "probe_cuda_inference.py"),
                "--chunk-tokens", "2048",
                "--prefix-tokens", "49152",
                "--output", str(results / "kernel-report.json"),
            ],
        },
        {
            "name": "qualification",
            "timeout_seconds": 2400,
            "allowed_exit_codes": [0],
            "argv": [
                str(python),
                str(scripts / "qualify_training.py"),
                *common,
                "--output-dir", str(results / "qualification"),
                "--run",
            ],
        },
        {
            "name": "training",
            "timeout_seconds": 9000,
            "allowed_exit_codes": [0],
            "argv": [
                str(python),
                str(scripts / "train_adapter.py"),
                *common,
                "--llm-config", str(root / INFERENCE_CONFIG),
                "--qualification", str(results / "qualification/training_qualification.json"),
                "--adapter-id", "main-" + root.name,
                "--output-dir", str(results / "training"),
                "--run",
            ],
        },
    ]

    def inference(arm: str, condition: str, timeout_seconds: int) -> None:
        for task in TASKS:
            plan.append({
                "name": f"{arm}-{task}",
                "timeout_seconds": timeout_seconds,
                "allowed_exit_codes": [0, 1],
                "argv": [
                    str(python),
                    str(scripts / "run_llm.py"),
                    "--bt-dir", str(root / "inputs/dev-eval" / task / "bt"),
                    "--config", str(root / INFERENCE_CONFIG),
                    "--variants", "main",
                    "--backend", "hf",
                    "--output-dir", str(results / arm / task),
                    "--adapter-spec", str(results / "training/adapter_spec.json"),
                    "--adapter-condition", condition,
                ],
            })

    inference("dev-control", "disabled", 1800)
    inference("dev-after", "enabled", 1800)
    return plan


def validate_kernel(path: Path | str) -> dict[str, Any]:
    report = loads(Path(path).read_bytes())
    names = {"first_prefill_gqa", "prefix_prefill_bool", "prefix_prefill_bfloat16", "single_token_decode_gqa"}
    rows = report.get("cases", [])
    if (report.get("status") != "passed" or report.get("probe_kind") != "llama31_bfloat16_sdpa_kernel_v1"
            or report.get("chunk_tokens") != 2048 or report.get("prefix_tokens") != 49152
            or report.get("math_backend_enabled") is not False or len(rows) != 4
            or {r.get("name") for r in rows} != names
            or any(r.get("status") != "passed" or r.get("finite_output") is not True
                   or not r.get("sdpa_operators") or any("math" in op for op in r["sdpa_operators"]) for r in rows)):
        raise ValueError("fresh 49k fused-only CUDA kernel report did not pass all four shapes")
    return fingerprint(path)


def validate_qualification(job_root: Path | str) -> dict[str, Any]:
    root = Path(job_root)
    qpath = root / "results/qualification/training_qualification.json"
    if not qpath.is_file():
        raise ValueError("qualification produced no training_qualification.json")
    report = loads(qpath.read_bytes())
    measurements = report.get("measurements") or {}
    if (report.get("status") != "completed"
            or report.get("synthetic") is not False
            or report.get("qualified_for_project_training") is not True
            or report.get("optimizer_acceptance") != "measured_reviewed_cuda_probe"
            or measurements.get("cuda_ooms") != 0
            or measurements.get("adapter_save_reload_inference_matched") is not True
            or measurements.get("frozen_base_unchanged") is not True):
        raise ValueError("CUDA qualification receipt did not pass all required checks")
    return {
        "receipt": fingerprint(qpath),
        "rows": report.get("rows"),
        "cuda_ooms": measurements.get("cuda_ooms"),
        "cuda_peak_allocated_bytes": measurements.get("cuda_peak_allocated_bytes"),
        "cuda_peak_reserved_bytes": measurements.get("cuda_peak_reserved_bytes"),
        "dev_metrics": measurements.get("dev_metrics"),
    }


def validate_training(job_root: Path | str) -> dict[str, Any]:
    root = Path(job_root)
    target = root / "results/training"
    spec_path = target / "adapter_spec.json"
    spec = AdapterSpec.model_validate(loads(spec_path.read_bytes()))
    verify_adapter(spec_path, expected=spec.compatibility())
    report = loads((target / "training_run_manifest.json").read_bytes())
    config = load_training_config(root / TRAIN_CONFIG)
    n_train = len(read_jsonl(root / "inputs/reviewed-data/dpo/train.jsonl"))
    n_dev = len(read_jsonl(root / "inputs/reviewed-data/dpo/dev.jsonl"))
    expected_pairs_seen = round(config.epochs * n_train)
    expected_steps = math.ceil(expected_pairs_seen / config.gradient_accumulation_steps)
    if (n_train != EXPECTED_TRAIN_ROWS or n_dev != EXPECTED_DEV_ROWS
            or report.get("status") != "completed"
            or report.get("optimizer_steps") != expected_steps
            or report.get("metrics", {}).get("train_pairs_seen") != expected_pairs_seen
            or (target / "training_config.yaml").read_bytes() != (root / TRAIN_CONFIG).read_bytes()
            or (target / "training_data_manifest.json").read_bytes()
               != (root / "inputs/reviewed-data/training_manifest.json").read_bytes()
            or (target / "training_qualification.json").read_bytes()
               != (root / "results/qualification/training_qualification.json").read_bytes()):
        raise ValueError("actual Step-A RPO training configuration, counts, qualification binding, or steps differ")
    return {
        "train_pairs": n_train,
        "dev_preferences": n_dev,
        "optimizer_steps": expected_steps,
        "train_pairs_seen": report["metrics"]["train_pairs_seen"],
        "train_loss": report["metrics"].get("train_loss"),
        "train_dpo_loss": report["metrics"].get("train_dpo_loss"),
        "train_nll_loss": report["metrics"].get("train_nll_loss"),
        "mean_grad_norm": report["metrics"].get("mean_grad_norm"),
        "final_lr": report["metrics"].get("final_lr"),
        "cuda_peak_allocated_bytes": report["metrics"].get("cuda_peak_allocated_bytes"),
        "cuda_peak_reserved_bytes": report["metrics"].get("cuda_peak_reserved_bytes"),
        "dev_metrics_after": {k: v for k, v in report["metrics"].items() if k.startswith("eval_")},
        "adapter_spec": fingerprint(spec_path),
    }


def validate_inference_loaded(output_dir: Path, stage_name: str) -> dict[str, Any]:
    """Fail fast if HF weights/tokenizer never loaded or CUDA placement was not validated."""
    manifest_path = Path(output_dir) / "run_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"{stage_name} produced no run_manifest.json; see its log")
    manifest = loads(manifest_path.read_bytes())
    runtime = manifest.get("backend_provenance") or {}
    if runtime.get("weights_loaded") is not True or runtime.get("tokenizer_loaded") is not True:
        raise RuntimeError(
            f"{stage_name} failed to load HF model weights/tokenizer "
            f"(weights_loaded={runtime.get('weights_loaded')}, tokenizer_loaded={runtime.get('tokenizer_loaded')}); see its log"
        )
    placement = runtime.get("device_placement")
    if not isinstance(placement, dict) or placement.get("validated") is not True:
        raise RuntimeError(f"{stage_name} did not record validated single-CUDA device placement; see its log")
    return {
        "n_inputs": manifest.get("n_inputs"),
        "n_predictions": manifest.get("n_predictions"),
        "n_completions": manifest.get("n_completions"),
        "status_counts": manifest.get("status_counts"),
        "all_requests_validated": (manifest.get("execution") or {}).get("all_requests_validated"),
    }


def run_stage(stage: dict[str, Any], *, cwd: Path, log_path: Path) -> dict[str, Any]:
    """GNU timeout terminates the child process group, including descendants."""
    started = time.monotonic()
    with Path(log_path).open("xb") as log:
        result = subprocess.run(
            ["timeout", "--signal=TERM", "--kill-after=30s",
             str(stage["timeout_seconds"]) + "s", *stage["argv"]],
            cwd=cwd,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return {
        "name": stage["name"],
        "argv": stage["argv"],
        "exit_code": result.returncode,
        "elapsed_seconds": time.monotonic() - started,
        "timeout_seconds": stage["timeout_seconds"],
        "log": fingerprint(log_path),
    }


def execute(job_root: Path | str) -> dict[str, Any]:
    from prepare_rpo_step_a import verify_payload

    root = Path(job_root).resolve()
    if Path(__file__).resolve() != root / "source/scripts/execute_rpo_step_a.py":
        raise ValueError("execute the exact frozen source in the transferred job")
    verify_payload(root)
    results = root / "results"
    results.mkdir(exist_ok=True)
    receipt_path = results / "train_run.json"
    if receipt_path.exists() or receipt_path.is_symlink():
        raise ValueError("Step-A RPO training output already exists; resume is not supported")

    # Recheck portable reviewed export, config, and exact 49,152-token budgets before any CUDA work.
    check_training(
        root / "inputs/reviewed-data",
        root / TRAIN_CONFIG,
        "main",
        results / "training",
        tokenizer_dir=root / "inputs/tokenizer",
    )

    report: dict[str, Any] = {
        "schema_version": 1,
        "kind": "rpo_step_a_train_and_dev_eval",
        "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "stages": [],
        "stage_summaries": {},
        "project_training_executed": False,
        "adapter_quality": "not_evaluated",
        "test_data_used": False,
    }
    _write(receipt_path, report)
    had_generation_errors = False
    try:
        for stage in build_plan(root):
            report["active_stage"] = stage["name"]
            _write(receipt_path, report)
            print("Running " + stage["name"], flush=True)
            event = run_stage(stage, cwd=root / "source", log_path=results / (stage["name"] + ".log"))
            report["stages"].append(event)
            _write(receipt_path, report)
            if event["exit_code"] not in stage["allowed_exit_codes"]:
                raise RuntimeError(f"{stage['name']} failed with exit {event['exit_code']}; see its log")
            if stage["name"] == "kernel":
                report["kernel_report"] = validate_kernel(results / "kernel-report.json")
            elif stage["name"] == "qualification":
                report["qualification"] = validate_qualification(root)
            elif stage["name"] == "training":
                report["training"] = validate_training(root)
                report["project_training_executed"] = True
            else:
                arm, task = stage["name"].rsplit("-", 1)
                summary = validate_inference_loaded(results / arm / task, stage["name"])
                report["stage_summaries"][stage["name"]] = summary
                if summary.get("status_counts", {}).get("error", 0) > 0 or summary.get("all_requests_validated") is not True:
                    had_generation_errors = True
        report["status"] = "completed_with_generation_errors" if had_generation_errors else "completed"
        report["adapter_quality"] = "dev_eval_collected_run_local_4way_verification"
        verify_payload(root)
    except Exception as exc:
        report.update(status="failed", failure={"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        report["completed_utc"] = datetime.now(timezone.utc).isoformat()
        _write(receipt_path, report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-root", type=Path, required=True)
    parser.add_argument("--run", action="store_true", help="execute actual CUDA qualification, Step-A RPO training, and dev evaluation")
    args = parser.parse_args(argv)
    if not args.run:
        print(json.dumps({"gpu_execution": "not_launched", "stages": build_plan(args.job_root)}, indent=2))
        return 0
    try:
        report = execute(args.job_root)
    except (OSError, ValueError, RuntimeError, KeyError, ImportError) as exc:
        print("Step-A RPO train error: " + str(exc), file=sys.stderr)
        return 2
    print(json.dumps({k: report[k] for k in ("status", "project_training_executed", "test_data_used")}))
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
