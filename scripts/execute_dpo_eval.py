#!/usr/bin/env python
"""Execute inference-only matched evaluation of an already-trained DPO adapter.

No qualification or training runs here. Every model operation runs in a separate
bounded subprocess: 49k fused-only SDPA kernel probe, literal pretrained NF4
baseline, matched adapter-disabled NF4 control, matched adapter-enabled NF4
treatment, and paired automatic comparison. No test input is used.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

if __name__ == "__main__":
    sys.dont_write_bytecode = True  # Frozen source inventories must stay immutable.

from telemetry_reasoning.eval.review import fingerprint, loads
from telemetry_reasoning.models.adapters import AdapterSpec, verify_adapter
from telemetry_reasoning.models.training_qualification import _write


TASKS = ("pick_up_object", "transport_object")
INFERENCE_CONFIG = "source/configs/llm-dpo-pilot-49k-v1.yaml"
ADAPTER_SPEC = "inputs/adapter/adapter_spec.json"


def build_plan(job_root: Path | str, python: str = sys.executable) -> list[dict]:
    root = Path(job_root).resolve()
    results, scripts = root / "results", root / "source/scripts"
    plan = [{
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
    }]

    def inference(arm: str, condition: str | None = None) -> None:
        for task in TASKS:
            argv = [
                str(python),
                str(scripts / "run_llm.py"),
                "--bt-dir", str(root / "inputs/evaluation" / task / "bt"),
                "--config", str(root / INFERENCE_CONFIG),
                "--variants", "main",
                "--backend", "hf",
                "--output-dir", str(results / arm / task),
            ]
            if condition:
                argv += [
                    "--adapter-spec", str(root / ADAPTER_SPEC),
                    "--adapter-condition", condition,
                ]
            plan.append({
                "name": f"{arm}-{task}",
                "timeout_seconds": 900,
                "allowed_exit_codes": [0, 1],
                "argv": argv,
            })

    inference("pretraining")
    inference("control", "disabled")
    inference("after", "enabled")
    plan.append({
        "name": "comparison",
        "timeout_seconds": 120,
        "allowed_exit_codes": [0, 1],
        "argv": [
            str(python),
            str(scripts / "compare_dpo_pilot.py"),
            "--before-dir", str(results / "control"),
            "--after-dir", str(results / "after"),
            "--pretraining-dir", str(results / "pretraining"),
            "--bt-dir", str(root / "inputs/evaluation"),
            "--manifest", str(root / "inputs/dataset_manifest.json"),
            "--cohort", str(root / "inputs/cohort.json"),
            "--adapter-spec", str(root / ADAPTER_SPEC),
            "--output-dir", str(results / "comparison"),
        ],
    })
    return plan


def validate_kernel(path: Path | str) -> dict:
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


def validate_inference_loaded(output_dir: Path, stage_name: str) -> None:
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


def run_stage(stage: dict, *, cwd: Path, log_path: Path) -> dict:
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


def execute(job_root: Path | str) -> dict:
    from prepare_dpo_eval import verify_payload

    root = Path(job_root).resolve()
    if Path(__file__).resolve() != root / "source/scripts/execute_dpo_eval.py":
        raise ValueError("execute the exact frozen source in the transferred job")
    verify_payload(root)
    spec_path = root / ADAPTER_SPEC
    spec = AdapterSpec.model_validate(loads(spec_path.read_bytes()))
    verified_adapter = verify_adapter(spec_path, expected=spec.compatibility())

    results = root / "results"
    results.mkdir(exist_ok=True)
    receipt_path = results / "eval_run.json"
    if receipt_path.exists() or receipt_path.is_symlink():
        raise ValueError("evaluation output already exists; resume is not supported")

    report = {
        "schema_version": 1,
        "kind": "trained_dpo_adapter_eval_execution",
        "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "stages": [],
        "retraining_performed": False,
        "adapter": verified_adapter.provenance(),
        "adapter_spec": fingerprint(spec_path),
        "adapter_quality": "not_evaluated",
        "test_data_used": False,
        "comparison_valid": False,
    }
    _write(receipt_path, report)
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
            elif stage["name"].startswith(("pretraining-", "control-", "after-")):
                arm, task = stage["name"].split("-", 1)
                validate_inference_loaded(results / arm / task, stage["name"])
        comparison = loads((results / "comparison/comparison.json").read_bytes())
        report["comparison_valid"] = comparison.get("comparison_valid") is True
        comparison_status = comparison.get("status")
        if comparison_status not in ("compared", "baseline_drift", "compared_with_generation_errors"):
            raise ValueError("comparison returned an unknown assessment status")
        report["comparison_status"] = comparison_status
        report["status"] = {
            "compared": "completed",
            "baseline_drift": "completed_with_baseline_drift",
            "compared_with_generation_errors": "completed_with_generation_errors",
        }[comparison_status]
        report["comparison"] = fingerprint(results / "comparison/comparison.json")
        report["explanation_quality"] = "requires_blinded_human_comparison_after_return"
        report["adapter_quality"] = "pilot_metrics_only_no_general_improvement_claim"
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
    parser.add_argument("--run", action="store_true", help="execute actual CUDA matched inference evaluation")
    args = parser.parse_args(argv)
    if not args.run:
        print(json.dumps({"gpu_execution": "not_launched", "retraining_performed": False,
                          "stages": build_plan(args.job_root)}, indent=2))
        return 0
    try:
        report = execute(args.job_root)
    except (OSError, ValueError, RuntimeError, KeyError, ImportError) as exc:
        print("DPO eval error: " + str(exc), file=sys.stderr)
        return 2
    print(json.dumps({k: report[k] for k in ("status", "retraining_performed", "comparison_valid")}))
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
