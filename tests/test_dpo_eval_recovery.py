"""Unit and integration tests for R09 adapter recovery and R10 inference-only eval pipeline.

All tests run on CPU using explicit synthetic fixtures; no GPU execution or model quality
improvement is claimed here.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest

from scripts import compare_dpo_pilot as comparison
from scripts import execute_dpo_eval as eval_exec
from scripts import prepare_dpo_eval as eval_prep
from scripts import recover_dpo_adapter as recovery
from scripts import verify_dpo_eval as eval_verify
from telemetry_reasoning.eval.review import digest, fingerprint
from telemetry_reasoning.models import training_qualification as qualification
from telemetry_reasoning.models.adapters import verify_adapter
from telemetry_reasoning.models.training import load_training_config

from test_adapters import adapter, hashed, rebind  # noqa: F401
from test_dpo_pilot_comparison import case as comparison_case  # noqa: F401
from test_dpo_pilot_runner import kernel
from test_verify_dpo_pilot import archive_for, freeze_source, read, receipts, write  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def failed_revision_run(tmp_path, receipts, monkeypatch):
    """Build a synthetic R09-like run that completed all training and failed only on revision=null."""
    job = receipts["job"]
    results = receipts["results"]
    target = results / "training"
    adp = receipts["adapter"]
    config = load_training_config(job / recovery.TRAIN_CONFIG)

    # Update the frozen training config in this synthetic job to match the fixture's rank=2, q_proj.
    import yaml
    cfg_path = job / recovery.TRAIN_CONFIG
    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw_cfg["training"]["lora_rank"] = 2
    raw_cfg["training"]["lora_alpha"] = 4
    raw_cfg["training"]["target_modules"] = ["q_proj"]
    cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")
    config = load_training_config(cfg_path)
    cfg_bytes = cfg_path.read_bytes()

    # Refresh qualification to match the adjusted fixture config.
    qdir = results / "qualification"
    (qdir / "training_config.yaml").write_bytes(cfg_bytes)
    q = read(receipts["qpath"])
    q["configuration"] = config.model_dump(mode="json")
    q["config_sha256"] = fingerprint(cfg_path)["sha256"]
    q["artifacts"] = {p.name: hashed(p) for p in qdir.iterdir() if p.name != "training_qualification.json"}
    write(receipts["qpath"], q)

    # Copy updated config and qualification into training dir.
    (target / "training_config.yaml").write_bytes(cfg_bytes)
    (target / "training_qualification.json").write_bytes(receipts["qpath"].read_bytes())

    # Simulate exact R09 failure: adapter_config.json has revision=null; receipt is marked failed;
    # adapter_spec.json retains stale pre-failure manifest hash.
    adp["config"]["revision"] = None
    adp["config"]["lora_alpha"] = config.lora_alpha
    adp["config"]["r"] = config.lora_rank
    adp["config"]["target_modules"] = list(config.target_modules)
    write(target / "adapter/adapter_config.json", adp["config"])

    # Update artifact inventory in receipt + spec before flipping receipt to failed.
    artifacts = {
        name: hashed(target / name)
        for name in adp["spec"]["files"]
        if name != "training_run_manifest.json"
    }
    adp["receipt"].update(
        status="completed",
        optimizer_acceptance="executed_on_reviewed_data",
        config_sha256=fingerprint(cfg_path)["sha256"],
        training_config=config.model_dump(mode="json"),
        qualification_sha256=fingerprint(receipts["qpath"])["sha256"],
        optimizer_steps=2,
        metrics={"optimizer_steps": 2, "train_pairs_seen": 3, "eval_loss": 0.5},
        changed_trainable_parameters=["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"],
        frozen_reference_checks=[{"row": 0, "before": [-10.0, -12.0], "after": [-10.0, -12.0], "atol": 0.02}],
        artifacts=artifacts,
    )
    write(target / "training_run_manifest.json", adp["receipt"])
    adp["spec"]["files"] = {**artifacts, "training_run_manifest.json": hashed(target / "training_run_manifest.json")}
    write(target / "adapter_spec.json", adp["spec"])

    # Now simulate the exact R09 post-write failure handler overwriting training_run_manifest.json.
    adp["receipt"]["status"] = "failed"
    adp["receipt"]["optimizer_acceptance"] = "not_accepted"
    adp["receipt"]["failure"] = {"type": "ValueError", "message": recovery.EXPECTED_FAILURE_MESSAGE}
    write(target / "training_run_manifest.json", adp["receipt"])

    write(results / "runner_exit.json", {
        "script_exit_code": 2,
        "input_hash_recheck_exit_code": 0,
        "hard_limit_seconds": 7200,
    })

    # Patch prepare_dpo_run.verify_payload for the synthetic job directory.
    orig_load_script = recovery._load_script

    def patched_load_script(path: Path, name: str):
        if path.name == "prepare_dpo_run.py":
            return SimpleNamespace(verify_payload=lambda root, require_reviews=True: {
                "status": "verified_portable_reviewed_payload",
                "sha256sum_files": 10,
            })
        return orig_load_script(path, name)

    monkeypatch.setattr(recovery, "_load_script", patched_load_script)
    return {
        "job": job,
        "results": results,
        "adapter": adp,
        "config": config,
        "output": tmp_path / "recovered",
    }


def test_recover_adapter_repairs_revision_preserves_weights_and_originals(failed_revision_run, tmp_path):
    job = failed_revision_run["job"]
    results = failed_revision_run["results"]
    archive = archive_for(tmp_path, results)
    orig_weights = results / "training/adapter/adapter_model.safetensors"
    orig_weights_sha = fingerprint(orig_weights)["sha256"]
    orig_receipt_sha = fingerprint(results / "training/training_run_manifest.json")["sha256"]
    orig_cfg_sha = fingerprint(results / "training/adapter/adapter_config.json")["sha256"]

    report = recovery.recover_adapter(
        job_root=job,
        results=results,
        return_archive=archive,
        output_dir=failed_revision_run["output"],
    )
    assert report["status"] == "recovered_and_verified"
    assert report["weights_unchanged"] is True
    assert report["original_artifacts_modified"] is False
    assert report["retraining_performed"] is False
    assert report["adapter_quality"] == "not_evaluated"
    assert report["recovered_artifacts"]["adapter/adapter_model.safetensors"]["sha256"] == orig_weights_sha

    # Recovered package passes strict production verify_adapter().
    pkg = failed_revision_run["output"] / "package"
    repaired_cfg = read(pkg / "adapter/adapter_config.json")
    assert repaired_cfg["revision"] == failed_revision_run["config"].revision
    recovered_receipt = read(pkg / "training_run_manifest.json")
    assert recovered_receipt["status"] == "completed"
    assert recovered_receipt["optimizer_acceptance"] == "executed_on_reviewed_data"
    assert "failure" not in recovered_receipt
    assert recovered_receipt["recovery"]["weights_unchanged"] is True
    assert recovered_receipt["recovery"]["original_training_run_manifest"]["sha256"] == orig_receipt_sha

    verified = verify_adapter(pkg / "adapter_spec.json", expected=failed_revision_run["adapter"]["expected"])
    assert verified.spec.adapter_id.endswith("-recovered")

    # Original files are byte-for-byte untouched.
    assert fingerprint(orig_weights)["sha256"] == orig_weights_sha
    assert fingerprint(results / "training/training_run_manifest.json")["sha256"] == orig_receipt_sha
    assert fingerprint(results / "training/adapter/adapter_config.json")["sha256"] == orig_cfg_sha


@pytest.mark.parametrize("defect", [
    "wrong_failure_message",
    "non_null_revision",
    "no_param_update",
    "no_save_reload",
    "bad_hash_recheck",
    "corrupt_weights",
    "bad_qualification",
    "empty_changed_params",
    "reference_drift",
    "existing_output",
])
def test_recover_adapter_refuses_any_defect_beyond_missing_revision(failed_revision_run, defect):
    job = failed_revision_run["job"]
    results = failed_revision_run["results"]
    target = results / "training"
    out = failed_revision_run["output"]

    if defect == "wrong_failure_message":
        r = read(target / "training_run_manifest.json")
        r["failure"]["message"] = "CUDA out of memory"
        write(target / "training_run_manifest.json", r)
    elif defect == "non_null_revision":
        c = read(target / "adapter/adapter_config.json")
        c["revision"] = "f" * 40
        write(target / "adapter/adapter_config.json", c)
        r = read(target / "training_run_manifest.json")
        r["artifacts"]["adapter/adapter_config.json"] = hashed(target / "adapter/adapter_config.json")
        write(target / "training_run_manifest.json", r)
    elif defect == "no_param_update":
        r = read(target / "training_run_manifest.json")
        r["parameter_update_verified"] = False
        write(target / "training_run_manifest.json", r)
    elif defect == "no_save_reload":
        r = read(target / "training_run_manifest.json")
        r["save_reload_verified"] = False
        write(target / "training_run_manifest.json", r)
    elif defect == "bad_hash_recheck":
        write(results / "runner_exit.json", {
            "script_exit_code": 2, "input_hash_recheck_exit_code": 1, "hard_limit_seconds": 7200,
        })
    elif defect == "corrupt_weights":
        (target / "adapter/adapter_model.safetensors").write_bytes(b"corrupted")
    elif defect == "bad_qualification":
        q = read(results / "qualification/training_qualification.json")
        q["measurements"]["cuda_ooms"] = 1
        write(results / "qualification/training_qualification.json", q)
        (target / "training_qualification.json").write_bytes(
            (results / "qualification/training_qualification.json").read_bytes()
        )
        r = read(target / "training_run_manifest.json")
        fp = hashed(target / "training_qualification.json")
        r["qualification_sha256"] = fp["sha256"]
        r["artifacts"]["training_qualification.json"] = fp
        write(target / "training_run_manifest.json", r)
    elif defect == "empty_changed_params":
        r = read(target / "training_run_manifest.json")
        r["changed_trainable_parameters"] = []
        write(target / "training_run_manifest.json", r)
    elif defect == "reference_drift":
        r = read(target / "training_run_manifest.json")
        r["frozen_reference_checks"] = [{"row": 0, "before": [-10.0], "after": [-9.5], "atol": 0.02}]
        write(target / "training_run_manifest.json", r)
    elif defect == "existing_output":
        out.mkdir()

    with pytest.raises(ValueError):
        recovery.recover_adapter(job_root=job, results=results, output_dir=out)
    if defect != "existing_output":
        assert not out.exists()


def test_eval_plan_runs_only_kernel_three_inference_arms_and_comparison(tmp_path):
    stages = eval_exec.build_plan(tmp_path, "/fixture/python")
    names = [s["name"] for s in stages]
    assert names == [
        "kernel",
        "pretraining-pick_up_object",
        "pretraining-transport_object",
        "control-pick_up_object",
        "control-transport_object",
        "after-pick_up_object",
        "after-transport_object",
        "comparison",
    ]
    assert not any(n in names for n in ("qualification", "training"))
    for stage in stages[1:3]:
        assert "--adapter-spec" not in stage["argv"]
    expected_spec = str(tmp_path.resolve() / "inputs/adapter/adapter_spec.json")
    for stage in stages[3:5]:
        assert stage["argv"][stage["argv"].index("--adapter-spec") + 1] == expected_spec
        assert stage["argv"][stage["argv"].index("--adapter-condition") + 1] == "disabled"
    for stage in stages[5:7]:
        assert stage["argv"][stage["argv"].index("--adapter-spec") + 1] == expected_spec
        assert stage["argv"][stage["argv"].index("--adapter-condition") + 1] == "enabled"
    assert stages[-1]["argv"][stages[-1]["argv"].index("--adapter-spec") + 1] == expected_spec


def test_eval_validate_inference_loaded_enforces_weights_tokenizer_and_placement(tmp_path):
    arm = tmp_path / "control/pick_up_object"
    arm.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="no run_manifest.json"):
        eval_exec.validate_inference_loaded(arm, "control-pick_up_object")
    write(arm / "run_manifest.json", {"backend_provenance": {"weights_loaded": False, "tokenizer_loaded": True}})
    with pytest.raises(RuntimeError, match="failed to load HF model weights/tokenizer"):
        eval_exec.validate_inference_loaded(arm, "control-pick_up_object")
    write(arm / "run_manifest.json", {"backend_provenance": {"weights_loaded": True, "tokenizer_loaded": True}})
    with pytest.raises(RuntimeError, match="validated single-CUDA device placement"):
        eval_exec.validate_inference_loaded(arm, "control-pick_up_object")
    write(arm / "run_manifest.json", {
        "backend_provenance": {
            "weights_loaded": True, "tokenizer_loaded": True,
            "device_placement": {"validated": True},
        },
    })
    eval_exec.validate_inference_loaded(arm, "control-pick_up_object")


@pytest.mark.parametrize("status,valid,expected", [
    ("completed", True, 0),
    ("completed_with_baseline_drift", False, 1),
    ("completed_with_generation_errors", True, 1),
])
def test_eval_cli_exit_codes_match_comparison_outcome(tmp_path, monkeypatch, status, valid, expected):
    monkeypatch.setattr(eval_exec, "execute", lambda root: {
        "status": status, "retraining_performed": False, "comparison_valid": valid,
    })
    assert eval_exec.main(["--job-root", str(tmp_path), "--run"]) == expected


def test_new_frozen_eval_and_recovery_entrypoints_write_no_bytecode(tmp_path):
    frozen = tmp_path / "source"
    for name in ("src", "scripts", "configs"):
        shutil.copytree(ROOT / name, frozen / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    env = {**os.environ, "PYTHONPATH": str(frozen / "src"), "PYTHONNOUSERSITE": "1"}
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    env.pop("PYTHONPYCACHEPREFIX", None)
    for script in ("recover_dpo_adapter.py", "execute_dpo_eval.py", "prepare_dpo_eval.py", "verify_dpo_eval.py"):
        result = subprocess.run(
            [sys.executable, str(frozen / "scripts" / script), "--help"],
            env=env, cwd=frozen, capture_output=True, text=True, timeout=20,
        )
        assert result.returncode == 0, result.stderr
        assert not list(frozen.rglob("__pycache__"))
        assert not list(frozen.rglob("*.pyc"))


@pytest.mark.parametrize("failure,expected", [("", 0), ("eval", 2), ("timeout", 124), ("pip", 3)])
def test_eval_shell_reuses_env_enforces_allocator_packages_return_and_preserves_existing(tmp_path, failure, expected):
    for command in ("bash", "tar", "sha256sum"):
        if not shutil.which(command):
            pytest.skip(command + " required")
    home = tmp_path / "home"
    job = tmp_path / "dpo-eval-20261125-r10"
    (job / "source").mkdir(parents=True)
    (job / "inputs/adapter").mkdir(parents=True)
    (job / "transfer_manifest.json").write_text("{}")
    (job / "inputs/adapter/adapter_spec.json").write_text("{}")
    (job / "SHA256SUMS").write_text(
        hashlib.sha256(b"{}").hexdigest() + "  inputs/adapter/adapter_spec.json\n"
        + hashlib.sha256(b"{}").hexdigest() + "  transfer_manifest.json\n"
    )
    py = home / "CMSC723/training-capacity-20261121-r06/.venv-training/bin/python"
    py.parent.mkdir(parents=True)
    calls = tmp_path / "calls.jsonl"
    py.write_text("#!" + sys.executable + "\n" + """
import json, os, pathlib, sys
args = sys.argv[1:]
with open(os.environ['FIXTURE_CALLS'], 'a') as f:
    f.write(json.dumps({
        'argv': args,
        'allocator': {k: os.environ.get(k) for k in ['PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_NO_CUDA_MEMORY_CACHING']},
    }) + '\\n')
if args and args[0] == '-':
    sys.stdin.read()
    print('{}')
if args[:3] == ['-m', 'pip', 'check'] and os.environ['FIXTURE_FAILURE'] == 'pip':
    sys.exit(3)
if args and args[0] == 'scripts/execute_dpo_eval.py':
    root = pathlib.Path(args[args.index('--job-root') + 1])
    (root / 'results/eval_run.json').write_text(json.dumps({'status': 'explicit_fixture_only_no_gpu'}))
    if os.environ['FIXTURE_FAILURE'] == 'eval':
        sys.exit(2)
    if os.environ['FIXTURE_FAILURE'] == 'timeout':
        sys.exit(124)
""")
    py.chmod(0o755)
    commands = tmp_path / "commands"
    commands.mkdir()
    for name, body in {
        "timeout": 'while [[ "$1" == --* ]]; do shift; done; shift; exec "$@"',
        "nvidia-smi": "echo fixture-snapshot; exit 1",
    }.items():
        target = commands / name
        target.write_text("#!/usr/bin/env bash\n" + body + "\n")
        target.chmod(0o755)
    env = dict(
        os.environ,
        HOME=str(home),
        PATH=str(commands) + os.pathsep + os.environ["PATH"],
        FIXTURE_CALLS=str(calls),
        FIXTURE_FAILURE=failure,
        PYTORCH_ALLOC_CONF="max_split_size_mb:64",
        PYTORCH_CUDA_ALLOC_CONF="backend:cudaMallocAsync",
        PYTORCH_NO_CUDA_MEMORY_CACHING="1",
    )
    env.pop("BNB_CUDA_VERSION", None)
    command = ["bash", str(ROOT / "scripts/run_dpo_eval.sh"), "--reuse-training-env", str(py.parent.parent)]
    result = subprocess.run(command, cwd=job, env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode == expected, result.stderr
    rows = [json.loads(line) for line in calls.read_text().splitlines()]
    assert all(r["allocator"] == {
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        "PYTORCH_CUDA_ALLOC_CONF": None,
        "PYTORCH_NO_CUDA_MEMORY_CACHING": None,
    } for r in rows)
    assert not any("install" in r["argv"] or "venv" in r["argv"] for r in rows)
    archive = home / "CMSC723/dpo-eval-results-20261125-r10.tar.gz"
    with tarfile.open(archive) as tar:
        receipt = json.load(tar.extractfile("results/runner_exit.json"))
        assert receipt["script_exit_code"] == expected
        assert receipt["input_hash_recheck_exit_code"] == 0
        assert receipt["hard_limit_seconds"] == 3600
        if failure != "pip":
            assert json.load(tar.extractfile("results/eval_exit.json"))["eval_exit_code"] == expected
    before = archive.read_bytes()
    again = subprocess.run(command, cwd=job, env=env, capture_output=True, timeout=20)
    assert again.returncode != 0 and archive.read_bytes() == before


def test_prepare_and_verify_dpo_eval_roundtrip_and_return_verification(comparison_case, tmp_path):
    """End-to-end CPU round-trip: package eval transfer -> simulate Alienware return -> verify locally."""
    case = comparison_case

    # 1. Stage a synthetic source_job + recovered_dir matching production schemas.
    source_job = tmp_path / "source-job"
    shutil.copytree(case["bt_dir"], source_job / "inputs/evaluation")
    shutil.copyfile(case["manifest"], source_job / "inputs/dataset_manifest.json")
    shutil.copyfile(case["cohort"], source_job / "inputs/cohort.json")

    recovered_dir = tmp_path / "recovered-adapter"
    shutil.copytree(case["adapter"]["root"], recovered_dir / "package")
    write(recovered_dir / "recovery_report.json", {
        "schema_version": 1, "kind": "dpo_adapter_recovery_report", "status": "recovered_and_verified",
    })

    # Package an isolated transfer using the current working tree.
    transfer_out = tmp_path / "dpo-eval-20261125-r10"
    packaged = eval_prep.package_eval(
        root=ROOT,
        source_job_root=source_job,
        recovered_dir=recovered_dir,
        output_dir=transfer_out,
    )
    assert packaged["status"] == "verified_fresh_extraction"
    assert packaged["retraining_performed"] is False
    assert packaged["test_data_used"] is False
    job = transfer_out / transfer_out.name
    assert (transfer_out / (transfer_out.name + ".tar.gz")).is_file()
    assert (transfer_out / (transfer_out.name + ".tar.gz.sha256")).is_file()

    # 2. Generate authoritative comparison over the comparison_case arms, simulating relocated HPC paths.
    def remote_paths(value):
        if isinstance(value, dict):
            return {
                key: "/home/unit/HPC/" + str(item).lstrip("/")
                if key == "path" and str(item).startswith("/") else remote_paths(item)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [remote_paths(item) for item in value]
        return value

    for arm in ("before", "after", "pretraining"):
        for manifest_path in case[arm].rglob("run_manifest.json"):
            write(manifest_path, remote_paths(read(manifest_path)))

    comp_report = comparison.compare_dpo_pilot(**{
        key: case[key] for key in (
            "before_dir", "after_dir", "bt_dir", "manifest", "cohort",
            "adapter_spec", "output_dir", "pretraining_dir",
        )
    })

    # 3. Assemble a complete simulated Alienware return directory + archive.
    returned = tmp_path / "returned/results"
    for name, src in (
        ("control", case["before"]),
        ("after", case["after"]),
        ("pretraining", case["pretraining"]),
        ("comparison", case["output_dir"]),
    ):
        shutil.copytree(src, returned / name)
    write(returned / "comparison/comparison.json", remote_paths(read(returned / "comparison/comparison.json")))
    write(returned / "kernel-report.json", kernel())
    write(returned / "runner_exit.json", {
        "script_exit_code": 0, "input_hash_recheck_exit_code": 0, "hard_limit_seconds": 3600,
    })
    write(returned / "eval_exit.json", {"eval_exit_code": 0, "log_exit_code": 0})
    write(returned / "environment.json", {
        "allocator": {"effective": eval_verify.ALLOCATOR_ENV},
        "package_versions": qualification.QLORA_PINS,
        "package_installation": "not_attempted",
    })

    stages = []
    remote_job = "/home/unit/CMSC723/" + job.name
    for stage in eval_exec.build_plan(job, "/home/unit/r06/.venv-training/bin/python"):
        log = returned / (stage["name"] + ".log")
        log.write_text("Explicit fixture log.\n")
        remote_argv = [arg.replace(str(job), remote_job) for arg in stage["argv"]]
        stages.append({**stage, "argv": remote_argv, "exit_code": 0, "log": fingerprint(log)})

    verified_adapter = verify_adapter(job / "inputs/adapter/adapter_spec.json", expected=case["adapter"]["expected"])
    write(returned / "eval_run.json", {
        "schema_version": 1,
        "kind": "trained_dpo_adapter_eval_execution",
        "status": "completed",
        "stages": stages,
        "retraining_performed": False,
        "adapter": verified_adapter.provenance(),
        "adapter_spec": fingerprint(job / "inputs/adapter/adapter_spec.json"),
        "kernel_report": fingerprint(returned / "kernel-report.json"),
        "comparison": fingerprint(returned / "comparison/comparison.json"),
        "comparison_valid": True,
        "comparison_status": comp_report["status"],
        "test_data_used": False,
    })
    return_archive = archive_for(tmp_path, returned)

    # 4. Run local CPU verification against the immutable job + return archive.
    verify_out = tmp_path / "return-verification"
    verified_return = eval_verify.verify_return(
        job_root=job,
        results=returned,
        output_dir=verify_out,
        return_archive=return_archive,
    )
    assert verified_return["status"] == "verified_completed_run"
    assert verified_return["artifact_verification"] == "passed"
    assert verified_return["retraining_performed"] is False
    assert verified_return["comparison_valid"] is True
    assert verified_return["test_data_used"] is False
    assert (verify_out / "comparison-local/report.md").is_file()
    assert not (job / "results").exists()

    # 5. Tampering with a returned stage log is refused and leaves no partial output dir.
    (returned / "kernel.log").write_text("tampered\n")
    bad_out = tmp_path / "bad-verification"
    with pytest.raises(ValueError, match="stage log"):
        eval_verify.verify_return(job_root=job, results=returned, output_dir=bad_out)
    assert not bad_out.exists()
