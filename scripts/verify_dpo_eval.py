#!/usr/bin/env python
"""Verify an Alienware inference-only DPO evaluation return on CPU against its immutable job.

No CUDA runtime is initialized. Return archive bytes, payload immutability, stage
logs, kernel probe, pinned runtime/allocator, adapter provenance, and independent
CPU recomputation of the paired dev comparison are all checked before reporting.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile
from typing import Any

if __name__ == "__main__":
    sys.dont_write_bytecode = True

from telemetry_reasoning.eval.review import check_sources, fingerprint, loads
from telemetry_reasoning.models.adapters import AdapterSpec, verify_adapter
from telemetry_reasoning.models import training_qualification as qualification


ROOT = Path(__file__).resolve().parents[1]
ALLOCATOR_ENV = {
    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    "PYTORCH_CUDA_ALLOC_CONF": None,
    "PYTORCH_NO_CUDA_MEMORY_CACHING": None,
}


def _json(path: Path) -> dict[str, Any]:
    fingerprint(path)
    value = loads(Path(path).read_bytes())
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object: " + str(path))
    return value


def _relative(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if (not isinstance(name, str) or not name or path.is_absolute() or ".." in path.parts
            or "\\" in name or path.as_posix() != name or any(ord(c) < 32 for c in name)):
        raise ValueError("unsafe returned artifact path")
    return path


def _inventory(root: Path) -> dict[str, dict[str, Any]]:
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("returned results must be a regular directory")
    found: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or (not path.is_file() and not path.is_dir()):
            raise ValueError("returned results contain a symlink or special file")
        if path.is_file():
            found[path.relative_to(root).as_posix()] = fingerprint(path)
    return found


def _script(name: str, root: Path = ROOT) -> Any:
    path = Path(root) / "scripts" / name
    spec = importlib.util.spec_from_file_location("_dpo_eval_verify_" + Path(name).stem, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load script {path}")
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


def _same_file(recorded: Any, local: Path, what: str) -> None:
    current = fingerprint(local)
    if not isinstance(recorded, dict) or any(recorded.get(key) != current[key] for key in ("sha256", "size_bytes")):
        raise ValueError(what + " file hash/size mismatch")


def verify_archive(archive_path: Path | str, results: Path | str) -> dict[str, Any]:
    """Check sidecar and every safe tar member byte for byte, without extraction."""
    archive_path, results = Path(archive_path), Path(results)
    actual = fingerprint(archive_path)
    sidecar = Path(str(archive_path) + ".sha256")
    fingerprint(sidecar)
    lines = sidecar.read_text(encoding="utf-8").splitlines()
    if len(lines) != 1 or lines[0] != actual["sha256"] + "  " + archive_path.name:
        raise ValueError("return archive SHA-256 sidecar mismatch")
    local = _inventory(results)
    seen, files = set(), set()
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            name = member.name.rstrip("/") if member.isdir() else member.name
            path = _relative(name)
            if path.parts[0] != "results" or name in seen or not (member.isfile() or member.isdir()):
                raise ValueError("unsafe, duplicate or unexpected return archive member")
            seen.add(name)
            if member.isdir():
                continue
            if len(path.parts) < 2:
                raise ValueError("invalid return archive file root")
            relative = PurePosixPath(*path.parts[1:]).as_posix()
            source = local.get(relative)
            if source is None or source["size_bytes"] != member.size:
                raise ValueError("return archive/extracted file set or size mismatch")
            handle, digest = archive.extractfile(member), hashlib.sha256()
            assert handle is not None
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
            if digest.hexdigest() != source["sha256"]:
                raise ValueError("return archive and extracted bytes differ: " + relative)
            files.add(relative)
    if files != set(local):
        raise ValueError("return archive/extracted file set mismatch")
    return {"archive": actual, "sidecar": fingerprint(sidecar), "verified_files": len(files)}


def _stages(job: Path, results: Path, pipeline: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    plan = _script("execute_dpo_eval.py", job / "source").build_plan(job)
    stages = pipeline.get("stages")
    if not isinstance(stages, list) or len(stages) > len(plan):
        raise ValueError("invalid eval pipeline stage list")
    for event, expected in zip(stages, plan):
        if (not isinstance(event, dict) or event.get("name") != expected["name"]
                or event.get("timeout_seconds") != expected["timeout_seconds"]
                or type(event.get("exit_code")) is not int or not isinstance(event.get("argv"), list)
                or len(event["argv"]) != len(expected["argv"])):
            raise ValueError("stage ordering/timeout/identity differs from frozen eval plan")
        old_root = None
        for arg in event["argv"]:
            marker = "/source/scripts/"
            if isinstance(arg, str) and marker in arg:
                old_root = arg.split(marker, 1)[0]
                break
        if old_root is None:
            raise ValueError("stage lacks an explicit frozen source script")
        expected_args = [str(arg).replace(str(job), "<JOB>") for arg in expected["argv"][1:]]
        actual_args = [str(arg).replace(old_root, "<JOB>") for arg in event["argv"][1:]]
        if actual_args != expected_args:
            raise ValueError("stage arguments differ from frozen eval plan")
        _same_file(event.get("log"), results / (event["name"] + ".log"), "stage log")
    if any(event["exit_code"] not in stage["allowed_exit_codes"] for event, stage in zip(stages[:-1], plan)):
        raise ValueError("pipeline proceeded beyond a rejected stage")
    return stages, plan


def _portable(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _portable(item) for key, item in value.items() if key != "path"}
    if isinstance(value, list):
        return [_portable(item) for item in value]
    return value


def _recompute_comparison(job: Path, results: Path, output: Path) -> dict[str, Any]:
    command = [
        sys.executable,
        str(job / "source/scripts/compare_dpo_pilot.py"),
        "--before-dir", str(results / "control"),
        "--after-dir", str(results / "after"),
        "--pretraining-dir", str(results / "pretraining"),
        "--bt-dir", str(job / "inputs/evaluation"),
        "--manifest", str(job / "inputs/dataset_manifest.json"),
        "--cohort", str(job / "inputs/cohort.json"),
        "--adapter-spec", str(job / "inputs/adapter/adapter_spec.json"),
        "--output-dir", str(output),
    ]
    env = {
        **os.environ,
        "PYTHONPATH": str(job / "source/src"),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    completed = subprocess.run(command, env=env, cwd=job / "source", capture_output=True, text=True, timeout=120)
    if completed.returncode not in (0, 1) or not (output / "comparison.json").is_file():
        raise ValueError("independent CPU comparison failed: " + completed.stderr[-2000:])
    local = _json(output / "comparison.json")
    saved = _json(results / "comparison/comparison.json")
    if _portable(saved) != _portable(local):
        raise ValueError("saved GPU comparison does not equal independently recomputed paired results")
    declared = saved.get("artifacts", {}).get("per_item.jsonl")
    _same_file(declared, results / "comparison/per_item.jsonl", "saved comparison artifact")
    if (results / "comparison/per_item.jsonl").read_bytes() != (output / "per_item.jsonl").read_bytes():
        raise ValueError("saved paired per-item results differ from independent recomputation")
    return local


def verify_return(
    *,
    job_root: Path,
    results: Path,
    output_dir: Path,
    return_archive: Path | None = None,
) -> dict[str, Any]:
    job, results, output = Path(job_root).resolve(), Path(results).resolve(), Path(output_dir)
    if output.exists() or output.is_symlink():
        raise ValueError("verification output must be fresh")
    if output.resolve() == job or output.resolve().is_relative_to(job) or output.resolve().is_relative_to(results):
        raise ValueError("verification output must be separate from immutable job and returned results")

    payload = _script("prepare_dpo_eval.py", job / "source").verify_payload(job)
    sources = list(_inventory(results).values())
    archive = verify_archive(return_archive, results) if return_archive else None

    runner = _json(results / "runner_exit.json")
    if (runner.get("input_hash_recheck_exit_code") != 0
            or runner.get("hard_limit_seconds") != 3600
            or type(runner.get("script_exit_code")) is not int):
        raise ValueError("runner input hash recheck failed or exit/timeout contract differs")

    pipeline_path, exit_path = results / "eval_run.json", results / "eval_exit.json"
    pipeline = _json(pipeline_path) if pipeline_path.exists() else None
    exited = _json(exit_path) if exit_path.exists() else None
    if exited is not None and (type(exited.get("eval_exit_code")) is not int
                               or exited.get("log_exit_code") != 0
                               or exited["eval_exit_code"] != runner["script_exit_code"]):
        raise ValueError("eval pipeline/tee/runner exit receipts disagree")

    completed = pipeline is not None and pipeline.get("status") in (
        "completed",
        "completed_with_baseline_drift",
        "completed_with_generation_errors",
    )
    if pipeline is not None:
        if (pipeline.get("schema_version") != 1
                or pipeline.get("kind") != "trained_dpo_adapter_eval_execution"
                or pipeline.get("retraining_performed") is not False
                or pipeline.get("test_data_used") is not False):
            raise ValueError("unknown eval pipeline receipt or test/retraining violation")
        stages, plan = _stages(job, results, pipeline)
        if completed and (len(stages) != len(plan)
                          or any(event["exit_code"] not in stage["allowed_exit_codes"]
                                 for event, stage in zip(stages, plan))
                          or exited is None):
            raise ValueError("completed eval pipeline lacks all accepted bounded stages")
        if not completed and pipeline.get("status") not in ("failed", "running"):
            raise ValueError("unknown incomplete eval pipeline state")
    elif runner["script_exit_code"] == 0:
        raise ValueError("successful runner lacks eval pipeline execution receipt")

    spec_path = job / "inputs/adapter/adapter_spec.json"
    spec = AdapterSpec.model_validate(_json(spec_path))
    adapter = verify_adapter(spec_path, expected=spec.compatibility())

    comparison = None
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix="." + output.name + "-", dir=output.parent))
    try:
        if completed:
            expected_exit = 0 if pipeline["status"] == "completed" else 1
            if runner["script_exit_code"] != expected_exit:
                raise ValueError("completed eval pipeline and runner status disagree")
            if pipeline.get("adapter") != adapter.provenance():
                raise ValueError("eval pipeline recorded adapter provenance differs from transferred adapter")
            _same_file(pipeline.get("adapter_spec"), spec_path, "adapter spec")
            _script("execute_dpo_eval.py", job / "source").validate_kernel(results / "kernel-report.json")
            _same_file(pipeline.get("kernel_report"), results / "kernel-report.json", "kernel receipt")
            _same_file(pipeline.get("comparison"), results / "comparison/comparison.json", "pipeline comparison")
            env = _json(results / "environment.json")
            if (env.get("allocator", {}).get("effective") != ALLOCATOR_ENV
                    or env.get("package_versions") != qualification.QLORA_PINS
                    or env.get("package_installation") != "not_attempted"):
                raise ValueError("runner environment differs from reused pinned allocator/runtime")
            comparison = _recompute_comparison(job, results, temporary / "comparison-local")
            mapping = {
                "compared": "completed",
                "baseline_drift": "completed_with_baseline_drift",
                "compared_with_generation_errors": "completed_with_generation_errors",
            }
            if (mapping.get(comparison["status"]) != pipeline["status"]
                    or pipeline.get("comparison_valid") is not comparison["comparison_valid"]):
                raise ValueError("pipeline and independently verified comparison assessment differ")
            status = "verified_" + pipeline["status"] + "_run"
        else:
            if runner["script_exit_code"] == 0:
                raise ValueError("incomplete eval pipeline cannot have successful runner exit")
            status = "verified_failed_run"

        check_sources(sources)
        report = {
            "schema_version": 1,
            "kind": "independent_dpo_eval_return_verification",
            "status": status,
            "artifact_verification": "passed",
            "retraining_performed": False,
            "portable_payload": payload,
            "runner_exit": runner,
            "pipeline_status": pipeline.get("status") if pipeline else "not_started_or_no_receipt",
            "adapter": adapter.provenance(),
            "comparison_valid": comparison.get("comparison_valid") if comparison else False,
            "comparison_status": comparison.get("status") if comparison else "not_verified",
            "explanation_quality_improvement_established": False,
            "test_data_used": False,
            "return_archive": archive,
            "returned_files": sources,
            "limitations": [
                "CPU verification confirms internal consistency and exact comparison recomputation.",
                "Tiny fixed dev changes (4 cases) do not establish general or statistical improvement.",
                "Explanation quality still requires blinded human comparison of changed usable responses.",
            ],
        }
        (temporary / "verification.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        if output.exists() or output.is_symlink():
            raise ValueError("verification output appeared during staging")
        os.rename(temporary, output)
        return report
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("job-root", "results", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--return-archive", type=Path)
    try:
        report = verify_return(**vars(parser.parse_args(argv)))
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError, tarfile.TarError) as exc:
        print("eval verification error: " + str(exc), file=sys.stderr)
        return 2
    print(json.dumps({
        key: report[key] for key in ("status", "artifact_verification", "retraining_performed", "comparison_valid")
    }))
    return 0 if report["status"] == "verified_completed_run" else 1


if __name__ == "__main__":
    raise SystemExit(main())
