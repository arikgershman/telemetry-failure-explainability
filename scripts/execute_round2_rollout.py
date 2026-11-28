#!/usr/bin/env python
"""Execute bounded GPU rollouts for Round-2 DPO expansion and 24-case dev evaluation.

Runs 7 separate subprocesses (no training, no test data):
  1. kernel: fresh 49k fused-only SDPA probe
  2-3. train-rollout-{pick_up_object,transport_object}: on-policy R09 NF4 adapter
       rollouts on 24 brand-new unique-prompt train pairs (for Round-2 review packet)
  4-5. dev-control-{pick_up_object,transport_object}: pre-DPO (adapter disabled)
       evaluation on all 24 unique fitting dev prompts from the 100-pair dev split
  6-7. dev-after-{pick_up_object,transport_object}: post-DPO R09 (adapter enabled)
       evaluation on the exact same 24 unique fitting dev prompts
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

    def stage(arm: str, input_subdir: str, condition: str, timeout_seconds: int) -> None:
        for task in TASKS:
            plan.append({
                "name": f"{arm}-{task}",
                "timeout_seconds": timeout_seconds,
                "allowed_exit_codes": [0, 1],
                "argv": [
                    str(python),
                    str(scripts / "run_llm.py"),
                    "--bt-dir", str(root / "inputs" / input_subdir / task / "bt"),
                    "--config", str(root / INFERENCE_CONFIG),
                    "--variants", "main",
                    "--backend", "hf",
                    "--output-dir", str(results / arm / task),
                    "--adapter-spec", str(root / ADAPTER_SPEC),
                    "--adapter-condition", condition,
                ],
            })

    stage("train-rollout", "train-rollout", "enabled", 1800)
    stage("dev-control", "dev-eval", "disabled", 1800)
    stage("dev-after", "dev-eval", "enabled", 1800)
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


def validate_inference_loaded(output_dir: Path, stage_name: str) -> dict:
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
    from prepare_round2_rollout import verify_payload

    root = Path(job_root).resolve()
    if Path(__file__).resolve() != root / "source/scripts/execute_round2_rollout.py":
        raise ValueError("execute the exact frozen source in the transferred job")
    verify_payload(root)
    spec_path = root / ADAPTER_SPEC
    spec = AdapterSpec.model_validate(loads(spec_path.read_bytes()))
    verified_adapter = verify_adapter(spec_path, expected=spec.compatibility())

    results = root / "results"
    results.mkdir(exist_ok=True)
    receipt_path = results / "rollout_run.json"
    if receipt_path.exists() or receipt_path.is_symlink():
        raise ValueError("rollout output already exists; resume is not supported")

    report = {
        "schema_version": 1,
        "kind": "round2_on_policy_rollout_and_dev_eval",
        "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "stages": [],
        "stage_summaries": {},
        "retraining_performed": False,
        "adapter": verified_adapter.provenance(),
        "adapter_spec": fingerprint(spec_path),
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
            else:
                arm, task = stage["name"].rsplit("-", 1)
                summary = validate_inference_loaded(results / arm / task, stage["name"])
                report["stage_summaries"][stage["name"]] = summary
                if summary.get("status_counts", {}).get("error", 0) > 0 or summary.get("all_requests_validated") is not True:
                    had_generation_errors = True
        report["status"] = "completed_with_generation_errors" if had_generation_errors else "completed"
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
    parser.add_argument("--run", action="store_true", help="execute actual CUDA rollouts and dev evaluation")
    args = parser.parse_args(argv)
    if not args.run:
        print(json.dumps({"gpu_execution": "not_launched", "retraining_performed": False,
                          "stages": build_plan(args.job_root)}, indent=2))
        return 0
    try:
        report = execute(args.job_root)
    except (OSError, ValueError, RuntimeError, KeyError, ImportError) as exc:
        print("Round-2 rollout error: " + str(exc), file=sys.stderr)
        return 2
    print(json.dumps({k: report[k] for k in ("status", "retraining_performed", "test_data_used")}))
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
