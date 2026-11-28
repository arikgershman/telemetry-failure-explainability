"""Comprehensive CPU tests for R12 Round-2 QLoRA DPO training, packaging, shell runner, and 3-way verification.

All tests execute on CPU using explicit synthetic fixtures; no GPU execution or model quality claim is asserted here.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import pytest

from scripts import execute_round2_train as r12_exec
from scripts import prepare_round2_train as r12_prep
from scripts import verify_round2_train as r12_verify
from telemetry_reasoning.eval.review import digest, fingerprint
from telemetry_reasoning.models import training_qualification as qualification
from telemetry_reasoning.models.adapters import verify_adapter
from telemetry_reasoning.models.llm import LLMConfig, load_llm_config
from telemetry_reasoning.models.prompts import build_prompt
from telemetry_reasoning.models.training import load_training_config
from telemetry_reasoning.schemas import Task

from test_adapters import adapter, hashed, rebind  # noqa: F401
from test_dpo_pilot_runner import kernel
from test_round2_rollout_and_review import _write_arm_outputs
from test_training_data import tree_for
from test_verify_dpo_pilot import archive_for, freeze_source, write

ROOT = Path(__file__).resolve().parents[1]


def test_r12_training_config_aligns_with_inference_config():
    train_cfg = load_training_config(ROOT / r12_prep.TRAIN_CONFIG)
    llm_cfg = load_llm_config(ROOT / r12_prep.INFERENCE_CONFIG)
    r12_prep._check_config_alignment(ROOT / r12_prep.TRAIN_CONFIG, ROOT / r12_prep.INFERENCE_CONFIG)
    assert train_cfg.profile == "cuda_bnb_nf4_dpo_20261120"
    assert train_cfg.quantization == llm_cfg.quantization == "bnb_nf4_bf16_v1"
    assert train_cfg.max_length == llm_cfg.context_window_tokens == 49152
    assert train_cfg.epochs == 3.0
    assert train_cfg.gradient_accumulation_steps == 4
    assert train_cfg.learning_rate == pytest.approx(5e-6)
    assert train_cfg.beta == pytest.approx(0.1)
    assert train_cfg.lora_dropout == 0.0


def test_r12_plan_has_exact_7_stages_and_generous_timeouts(tmp_path):
    job = tmp_path / "dpo-round2-train-20261128-r12"
    stages = r12_exec.build_plan(job, "/fixture/python")
    assert [(s["name"], s["timeout_seconds"]) for s in stages] == [
        ("kernel", 180),
        ("qualification", 2400),
        ("training", 9000),
        ("dev-control-pick_up_object", 1800),
        ("dev-control-transport_object", 1800),
        ("dev-after-pick_up_object", 1800),
        ("dev-after-transport_object", 1800),
    ]
    train_argv = stages[2]["argv"]
    assert train_argv[train_argv.index("--adapter-id") + 1] == "main-dpo-round2-train-20261128-r12"
    assert train_argv[train_argv.index("--config") + 1] == str(job.resolve() / r12_exec.TRAIN_CONFIG)
    assert train_argv[train_argv.index("--llm-config") + 1] == str(job.resolve() / r12_exec.INFERENCE_CONFIG)
    expected_spec = str(job.resolve() / "results/training/adapter_spec.json")
    for stage in stages[3:5]:
        assert stage["argv"][stage["argv"].index("--adapter-spec") + 1] == expected_spec
        assert stage["argv"][stage["argv"].index("--adapter-condition") + 1] == "disabled"
    for stage in stages[5:7]:
        assert stage["argv"][stage["argv"].index("--adapter-spec") + 1] == expected_spec
        assert stage["argv"][stage["argv"].index("--adapter-condition") + 1] == "enabled"


def test_r12_validate_helpers_fail_closed(tmp_path):
    with pytest.raises(ValueError, match="no training_qualification.json"):
        r12_exec.validate_qualification(tmp_path)
    qpath = tmp_path / "results/qualification/training_qualification.json"
    write(qpath, {"status": "completed", "synthetic": True})
    with pytest.raises(ValueError, match="did not pass"):
        r12_exec.validate_qualification(tmp_path)
    write(qpath, {
        "status": "completed", "synthetic": False, "qualified_for_project_training": True,
        "optimizer_acceptance": "measured_reviewed_cuda_probe", "rows": {"train": 32, "dev": 8},
        "measurements": {
            "cuda_ooms": 0, "adapter_save_reload_inference_matched": True,
            "frozen_base_unchanged": True, "cuda_peak_allocated_bytes": 100, "cuda_peak_reserved_bytes": 200,
        },
    })
    assert r12_exec.validate_qualification(tmp_path)["cuda_ooms"] == 0

    arm = tmp_path / "results/dev-after/pick_up_object"
    arm.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="no run_manifest.json"):
        r12_exec.validate_inference_loaded(arm, "dev-after-pick_up_object")
    write(arm / "run_manifest.json", {"backend_provenance": {"weights_loaded": True, "tokenizer_loaded": True}})
    with pytest.raises(RuntimeError, match="device placement"):
        r12_exec.validate_inference_loaded(arm, "dev-after-pick_up_object")
    write(arm / "run_manifest.json", {
        "backend_provenance": {
            "weights_loaded": True, "tokenizer_loaded": True, "device_placement": {"validated": True},
        },
        "n_inputs": 9, "n_predictions": 9, "n_completions": 9,
        "status_counts": {"ok": 9}, "execution": {"all_requests_validated": True},
    })
    assert r12_exec.validate_inference_loaded(arm, "dev-after-pick_up_object")["status_counts"] == {"ok": 9}


@pytest.mark.parametrize("status,expected", [
    ("completed", 0),
    ("completed_with_generation_errors", 1),
])
def test_r12_cli_exit_codes(tmp_path, monkeypatch, status, expected):
    monkeypatch.setattr(r12_exec, "execute", lambda root: {
        "status": status, "project_training_executed": True, "test_data_used": False,
    })
    assert r12_exec.main(["--job-root", str(tmp_path), "--run"]) == expected


def test_r12_frozen_entrypoints_write_no_bytecode(tmp_path):
    frozen = tmp_path / "source"
    for name in ("src", "scripts", "configs"):
        shutil.copytree(ROOT / name, frozen / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    env = {**os.environ, "PYTHONPATH": str(frozen / "src"), "PYTHONNOUSERSITE": "1"}
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    env.pop("PYTHONPYCACHEPREFIX", None)
    for script in ("execute_round2_train.py", "prepare_round2_train.py", "verify_round2_train.py"):
        result = subprocess.run(
            [sys.executable, str(frozen / "scripts" / script), "--help"],
            env=env, cwd=frozen, capture_output=True, text=True, timeout=20,
        )
        assert result.returncode == 0, result.stderr
        assert not list(frozen.rglob("__pycache__"))
        assert not list(frozen.rglob("*.pyc"))


@pytest.mark.parametrize("failure,expected", [("", 0), ("train", 2), ("timeout", 124), ("pip", 3), ("tamper", 2)])
def test_r12_shell_runner_reuses_env_enforces_allocator_and_packages_return(tmp_path, failure, expected):
    for command in ("bash", "tar", "sha256sum"):
        if not shutil.which(command):
            pytest.skip(command + " required")
    home = tmp_path / "home"
    job = tmp_path / "dpo-round2-train-20261128-r12"
    (job / "source").mkdir(parents=True)
    for rel in (
        "transfer_manifest.json",
        "inputs/reviewed-data/training_manifest.json",
        "inputs/tokenizer/tokenizer.json",
        "inputs/dev_eval_cohort.json",
    ):
        p = job / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}")
    digest_empty = hashlib.sha256(b"{}").hexdigest()
    (job / "SHA256SUMS").write_text(
        "".join(f"{digest_empty}  {rel}\n" for rel in (
            "inputs/dev_eval_cohort.json",
            "inputs/reviewed-data/training_manifest.json",
            "inputs/tokenizer/tokenizer.json",
            "transfer_manifest.json",
        ))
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
if args and args[0] == 'scripts/execute_round2_train.py':
    root = pathlib.Path(args[args.index('--job-root') + 1])
    (root / 'results/train_run.json').write_text(json.dumps({'status': 'explicit_fixture_only'}))
    if os.environ['FIXTURE_FAILURE'] == 'tamper':
        (root / 'transfer_manifest.json').write_text('{"tampered":true}')
    elif os.environ['FIXTURE_FAILURE'] == 'train':
        sys.exit(2)
    elif os.environ['FIXTURE_FAILURE'] == 'timeout':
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
    cmd = ["bash", str(ROOT / "scripts/run_round2_train.sh"), "--reuse-training-env", str(py.parent.parent)]
    result = subprocess.run(cmd, cwd=job, env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode == expected, result.stderr
    rows = [json.loads(line) for line in calls.read_text().splitlines()]
    assert all(r["allocator"] == {
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        "PYTORCH_CUDA_ALLOC_CONF": None,
        "PYTORCH_NO_CUDA_MEMORY_CACHING": None,
    } for r in rows)
    archive = home / "CMSC723/dpo-round2-train-results-20261128-r12.tar.gz"
    with tarfile.open(archive) as tar:
        receipt = json.load(tar.extractfile("results/runner_exit.json"))
        assert receipt["script_exit_code"] == expected
        assert receipt["hard_limit_seconds"] == 14400
        assert receipt["input_hash_recheck_exit_code"] == (1 if failure == "tamper" else 0)
        if failure not in ("pip",):
            assert json.load(tar.extractfile("results/train_exit.json"))["train_exit_code"] == (
                0 if failure == "tamper" else expected
            )
    # Re-run must be refused without modifying return archive.
    before = archive.read_bytes()
    again = subprocess.run(cmd, cwd=job, env=env, capture_output=True, timeout=20)
    assert again.returncode != 0 and archive.read_bytes() == before

    # BNB_CUDA_VERSION must be refused.
    job2 = tmp_path / "dpo-round2-train-20261128-r99"
    shutil.copytree(job, job2, ignore=shutil.ignore_patterns("results"))
    if failure == "tamper":
        (job2 / "transfer_manifest.json").write_text("{}")
    env_bnb = {**env, "BNB_CUDA_VERSION": "124"}
    bnb_res = subprocess.run(cmd, cwd=job2, env=env_bnb, capture_output=True, text=True, timeout=20)
    assert bnb_res.returncode == 2
    assert "BNB_CUDA_VERSION" in bnb_res.stderr


def _build_verified_r12_fixture(tmp_path: Path, adapter_fixture: dict, monkeypatch):
    """Build a complete synthetic R12 job + completed return + R11 baseline for 3-way verifier testing."""
    job = tmp_path / "dpo-round2-train-20261128-r12"
    results = tmp_path / "returned/results"
    r11_results = tmp_path / "r11-returned/results"
    freeze_source(job)

    # Set up reviewed-data with 1 train + 1 dev rows matching adapter_fixture's selected_records
    # (3.0 epochs * 1 = 3 exposures; grad_accum=4 -> ceil(3/4) = 1 optimizer step).
    data = job / "inputs/reviewed-data"
    (data / "dpo").mkdir(parents=True)
    (data / "dpo/train.jsonl").write_text('{"fixture":1}\n', encoding="utf-8")
    (data / "dpo/dev.jsonl").write_text('{"fixture":1}\n', encoding="utf-8")
    (data / "training_manifest.json").write_bytes((adapter_fixture["root"] / "training_data_manifest.json").read_bytes())
    write(job / "plan.json", {"reviewed_rows": {"train": 1, "dev": 1}})

    config_path = job / r12_verify.TRAIN_CONFIG
    config = load_training_config(config_path)
    config_bytes = config_path.read_bytes()

    # Build 2 dev BTs per task (4 total: 2 unreviewed, 1 r09_dev_packet, 1 round2_dev_packet).
    cfg = LLMConfig(
        quantization="bnb_nf4_bf16_v1", prompt_serialization="telemetry_columnar_v1",
        decoding_constraint="observed_json_v2", context_window_tokens=49152, max_new_tokens=2048,
    )
    dev_pairs, dev_equiv = [], []
    memberships = ["r09_dev_packet", "unreviewed_dev", "round2_dev_packet", "unreviewed_dev"]
    idx = 0
    for task in Task:
        for local_i, pid in enumerate(("0101", "0102")):
            tree = tree_for(task, pid)
            tree.subtasks[0].failure_samples[0].ee_pos[0] += 0.001 * (idx + 1)
            bt_path = job / "inputs/dev-eval" / task.value / "bt" / f"pair_{pid}_bt.json"
            bt_path.parent.mkdir(parents=True, exist_ok=True)
            bt_path.write_text(tree.model_dump_json(indent=2) + "\n", encoding="utf-8")
            prompt = build_prompt(tree, "main", serialization=cfg.prompt_serialization)
            dev_pairs.append({
                "task": task.value, "pair_id": pid, "split": "dev",
                "initial_condition_id": f"{50 + idx}", "failure_mode": tree.metadata.failure_mode.value,
                "input_tokens": 40, "prompt_sha256": prompt.prompt_sha256,
                "dev_membership": memberships[idx],
            })
            dev_equiv.append({
                "task": task.value, "canonical_pair_id": pid,
                "initial_condition_id": f"{50 + idx}", "failure_mode": tree.metadata.failure_mode.value,
                "prompt_sha256": prompt.prompt_sha256, "input_tokens": 40,
                "equivalent_pair_ids": [pid, f"{pid}b"] if local_i == 0 else [pid],
                "multiplicity": 2 if local_i == 0 else 1,
            })
            idx += 1
    write(job / "inputs/dev_eval_cohort.json", {
        "schema_version": 1, "dev_eval_pairs": dev_pairs, "dev_prompt_equivalence": dev_equiv,
    })

    # Qualification receipt matching frozen job/source/src.
    qdir = results / "qualification"
    qdir.mkdir(parents=True)
    (qdir / "training_config.yaml").write_bytes(config_bytes)
    (qdir / "training_data_manifest.json").write_bytes((data / "training_manifest.json").read_bytes())
    (qdir / "optimizer.pt").write_bytes(b"explicit non-pickle optimizer fixture")
    runtime = dict(
        device="cuda", dtype="bfloat16", quantization=config.quantization,
        cuda_build="13.0", cuda_name="unit fixture only", cuda_capability=[12, 0],
        cuda_total_bytes=32 * 1024**3, package_versions=qualification.QLORA_PINS,
        sdk_implementation_sha256={}, attention_policy="sdpa_fused_only_no_math_fallback_v1",
        allocator={"backend": "native", "environment": r12_verify.ALLOCATOR_ENV},
    )
    sources = r12_verify._model_sources(job)
    implementation = {"/home/unit/job/source/src/telemetry_reasoning/models/" + name: value for name, value in sources.items()}
    qpath = qdir / "training_qualification.json"
    q_doc = dict(
        status="completed", synthetic=False, qualified_for_project_training=True,
        training_acceptance="reviewed_annotations_supplied", optimizer_acceptance="measured_reviewed_cuda_probe",
        profile_id=config.profile, qualification_scope="reviewed_export_cuda_optimizer_probe",
        model_variant="main", runtime=runtime, configuration=config.model_dump(mode="json"),
        implementation_sha256=implementation, config_sha256=fingerprint(config_path)["sha256"],
        input_sha256=r12_verify._hashes(data), rows={"train": 1, "dev": 1},
        artifacts={p.name: hashed(p) for p in qdir.iterdir()},
        measurements=dict(
            adapter_save_reload_inference_matched=True, frozen_base_unchanged=True,
            optimizer_steps=1, changed_trainable_parameters=["explicit_fixture_only"],
            optimizer_state_reloaded=True, activation_checkpointing_enabled_for_backward=True,
            frozen_reference_checks=[{"fixture": True}], all_train_dev_rows_token_and_mask_audited=2,
            losses=[0.6], gradient_norms=[1.2], dev_metrics={"eval_loss": 0.55},
            effective_trainer_arguments={
                "completion_only_lm_head": True, "ref_logps_precomputed": True, "quantization": config.quantization,
            },
            cuda_ooms=0, cuda_peak_allocated_bytes=1000, cuda_peak_reserved_bytes=2000,
        ),
    )
    write(qpath, q_doc)

    # Training receipt + R12 adapter.
    r12_train_dir = results / "training"
    shutil.copytree(adapter_fixture["root"], r12_train_dir)
    r12_adp = copy.deepcopy(adapter_fixture)
    r12_adp.update(root=r12_train_dir, path=r12_train_dir / "adapter_spec.json")
    compat = r12_adp["expected"]
    compat.update(
        base_model_id=config.model_id, base_revision=config.revision,
        tokenizer_id=config.model_id, tokenizer_revision=config.revision,
        quantization=config.quantization, dtype=config.dtype,
        prompt_serialization="telemetry_columnar_v1", output_protocol="observed_json_v2",
        response_policy="strict_json_v1",
    )
    r12_adp["spec"].update(compat, adapter_id="main-dpo-round2-train-20261128-r12",
                           bitsandbytes_version=qualification.QLORA_PINS["bitsandbytes"])
    r12_adp["config"].update(base_model_name_or_path=config.model_id, revision=config.revision)
    r12_adp["receipt"]["adapter_compatibility"] = copy.deepcopy(compat)
    for name, raw in (("training_config.yaml", config_bytes), ("training_qualification.json", qpath.read_bytes())):
        (r12_train_dir / name).write_bytes(raw)
        r12_adp["spec"]["files"][name] = hashed(r12_train_dir / name)
    training_names = {
        "training.py", "training_data.py", "prompts.py", "llm.py", "qlora_dpo.py",
        "adapters.py", "training_qualification.py", "prompt_serialization.py", "constrained_bytes.py",
    }
    r12_adp["receipt"].update(
        input_sha256=r12_verify._hashes(data), config_sha256=fingerprint(config_path)["sha256"],
        training_config=config.model_dump(mode="json"), runtime=runtime,
        implementation_sha256={name: sources[name] for name in training_names},
        qualification_sha256=fingerprint(qpath)["sha256"], optimizer_steps=1,
        metrics={"train_pairs_seen": 3, "train_loss": 0.58, "eval_loss": 0.42, "eval_reward_accuracy": 1.0, "eval_margin": 2.4},
    )
    rebind(r12_adp, receipt=True, config=True)
    verified_r12 = verify_adapter(r12_adp["path"], expected=compat)

    # Separate R11 (Round-1 R09) adapter fixture.
    r11_pkg = tmp_path / "r11-adapter"
    shutil.copytree(r12_train_dir, r11_pkg)
    r11_adp = copy.deepcopy(r12_adp)
    r11_adp.update(root=r11_pkg, path=r11_pkg / "adapter_spec.json")
    r11_adp["spec"]["adapter_id"] = "main-dpo-pilot-20261123-r09-recovered"
    rebind(r11_adp, receipt=True)
    verified_r11 = verify_adapter(r11_adp["path"], expected=compat)

    # Write matched 24-case-style dev arms:
    # Base (dev-control): 1/4 correct (abstain on 0101 pickup, wrong on 0102 pickup & 0101 transport, right on 0102 transport)
    # Round-1 (R11 dev-after): 2/4 correct (fixes 0101 pickup!)
    # Round-2 (R12 dev-after): 4/4 correct (fixes 0102 pickup and 0101 transport too!)
    for task in ("pick_up_object", "transport_object"):
        rows = [r for r in dev_pairs if r["task"] == task]
        base_overrides = {"0102": "orientation_error"} if task == "pick_up_object" else {"0101": "early_gripper_release"}
        base_abstains = {"0101"} if task == "pick_up_object" else set()
        r1_overrides = {"0102": "orientation_error"} if task == "pick_up_object" else {"0101": "early_gripper_release"}
        _write_arm_outputs(results / "dev-control" / task, job / "inputs/dev-eval", rows, cfg, verified_r12,
                           "adapter_disabled", mode_override=base_overrides, abstain_ids=base_abstains)
        _write_arm_outputs(results / "dev-after" / task, job / "inputs/dev-eval", rows, cfg, verified_r12,
                           "adapter_enabled")
        _write_arm_outputs(r11_results / "dev-control" / task, job / "inputs/dev-eval", rows, cfg, verified_r11,
                           "adapter_disabled", mode_override=base_overrides, abstain_ids=base_abstains)
        _write_arm_outputs(r11_results / "dev-after" / task, job / "inputs/dev-eval", rows, cfg, verified_r11,
                           "adapter_enabled", mode_override=r1_overrides)

    # Kernel, environment, stage logs, train_run.json, train_exit.json, runner_exit.json.
    write(results / "kernel-report.json", kernel())
    write(results / "environment.json", {
        "package_versions": qualification.QLORA_PINS,
        "package_installation": "not_attempted",
        "allocator": {"effective": r12_verify.ALLOCATOR_ENV},
    })
    plan = r12_exec.build_plan(job, "/home/a7l6/venv/bin/python")
    stages = []
    for st in plan:
        log = results / (st["name"] + ".log")
        log.write_text(f"fixture log for {st['name']}\n", encoding="utf-8")
        argv_remote = [a.replace(str(job), "/home/a7l6/CMSC723/dpo-round2-train-20261128-r12") for a in st["argv"]]
        stages.append({
            "name": st["name"], "argv": argv_remote, "exit_code": 0,
            "elapsed_seconds": 1.0, "timeout_seconds": st["timeout_seconds"],
            "log": fingerprint(log),
        })
    write(results / "train_run.json", {
        "schema_version": 1, "kind": "round2_reviewed_dpo_train_and_dev_eval",
        "status": "completed", "project_training_executed": True, "test_data_used": False,
        "stages": stages, "kernel_report": fingerprint(results / "kernel-report.json"),
    })
    write(results / "train_exit.json", {"train_exit_code": 0, "log_exit_code": 0})
    write(results / "runner_exit.json", {
        "script_exit_code": 0, "input_hash_recheck_exit_code": 0, "hard_limit_seconds": 14400,
    })

    # Patch prepare_round2_train.verify_payload inside the copied frozen job for unit speed.
    (job / "source/scripts/prepare_round2_train.py").write_text(
        "def verify_payload(job_root): return {'status': 'verified_fixture_payload', 'test_data_used': False}\n",
        encoding="utf-8",
    )
    archive = archive_for(tmp_path, results)
    return {
        "job": job, "results": results, "archive": archive,
        "r11_results": r11_results, "r11_spec": r11_adp["path"],
        "r12_adp": r12_adp, "qpath": qpath, "q_doc": q_doc,
        "cfg": cfg, "dev_pairs": dev_pairs, "verified_r12": verified_r12,
    }


def test_r12_verify_return_3way_comparison_and_zero_drift(tmp_path, adapter, monkeypatch):
    fx = _build_verified_r12_fixture(tmp_path, adapter, monkeypatch)
    out = tmp_path / "verification"
    report = r12_verify.verify_return(
        job_root=fx["job"], results=fx["results"], output_dir=out,
        return_archive=fx["archive"], r11_results=fx["r11_results"], r11_adapter_spec=fx["r11_spec"],
    )
    assert report["status"] == "verified_completed_run"
    assert report["artifact_verification"] == "passed"
    assert report["project_training_executed"] is True
    assert report["comparison_valid"] is True
    assert report["test_data_used"] is False
    assert report["evidence"]["optimizer_steps"] == 1
    assert report["evidence"]["train_pairs_seen"] == 3

    comp = json.loads((out / "comparison/comparison.json").read_text(encoding="utf-8"))
    assert comp["kind"] == "round2_3way_dev_comparison"
    assert comp["status"] == "compared"
    assert comp["baseline_drift_vs_r11"]["zero_drift"] is True
    assert comp["baseline_drift_vs_r11"]["n_exact_completion_matches"] == 4
    assert comp["arms"]["base"]["diagnosis"]["joint_accuracy"] == pytest.approx(0.25)
    assert comp["arms"]["round1"]["diagnosis"]["joint_accuracy"] == pytest.approx(0.50)
    assert comp["arms"]["round2"]["diagnosis"]["joint_accuracy"] == pytest.approx(1.00)
    assert comp["weighted"]["base"]["joint_accuracy"] == pytest.approx(1 / 6)
    assert comp["weighted"]["round1"]["joint_accuracy"] == pytest.approx(3 / 6)
    assert comp["weighted"]["round2"]["joint_accuracy"] == pytest.approx(1.0)
    assert set(comp["by_dev_membership"]) == {"r09_dev_packet", "round2_dev_packet", "unreviewed_dev"}
    assert len(comp["transitions"]["base_to_round2"]["improved_joint"]) == 3
    assert len(comp["transitions"]["round1_to_round2"]["improved_joint"]) == 2
    assert comp["transitions"]["round1_to_round2"]["regressed_joint"] == []
    report_md = (out / "comparison/report.md").read_text(encoding="utf-8")
    assert "Round-1 DPO (R09)" in report_md and "Round-2 DPO (R12)" in report_md


def test_r12_verify_return_flags_baseline_drift_and_refuses_tampering(tmp_path, adapter, monkeypatch):
    fx = _build_verified_r12_fixture(tmp_path, adapter, monkeypatch)
    # 1. Inject baseline drift between R12 dev-control and R11 dev-control.
    pickup_rows = [r for r in fx["dev_pairs"] if r["task"] == "pick_up_object"]
    _write_arm_outputs(fx["results"] / "dev-control/pick_up_object", fx["job"] / "inputs/dev-eval",
                       pickup_rows, fx["cfg"], fx["verified_r12"], "adapter_disabled")
    drifted = r12_verify.verify_return(
        job_root=fx["job"], results=fx["results"], output_dir=tmp_path / "drift-check",
        r11_results=fx["r11_results"], r11_adapter_spec=fx["r11_spec"],
    )
    assert drifted["status"] == "verified_baseline_drift_run"
    assert drifted["comparison_valid"] is False

    # 2. Tamper optimizer_steps -> must fail closed.
    fx["r12_adp"]["receipt"]["optimizer_steps"] = 2
    rebind(fx["r12_adp"], receipt=True)
    with pytest.raises(ValueError, match="training steps"):
        r12_verify.verify_return(job_root=fx["job"], results=fx["results"], output_dir=tmp_path / "tamper-steps")


def test_r12_verify_return_handles_intact_failed_run_without_claiming_success(tmp_path, adapter, monkeypatch):
    fx = _build_verified_r12_fixture(tmp_path, adapter, monkeypatch)
    write(fx["results"] / "train_run.json", {
        "schema_version": 1, "kind": "round2_reviewed_dpo_train_and_dev_eval",
        "status": "failed", "project_training_executed": False, "test_data_used": False,
        "stages": [json.loads((fx["results"] / "train_run.json").read_text())["stages"][0]],
    })
    write(fx["results"] / "train_exit.json", {"train_exit_code": 2, "log_exit_code": 0})
    write(fx["results"] / "runner_exit.json", {
        "script_exit_code": 2, "input_hash_recheck_exit_code": 0, "hard_limit_seconds": 14400,
    })
    shutil.rmtree(fx["results"] / "training")
    report = r12_verify.verify_return(job_root=fx["job"], results=fx["results"], output_dir=tmp_path / "failed-check")
    assert report["status"] == "verified_failed_run"
    assert report["project_training_executed"] is False
    assert report["comparison_valid"] is False
