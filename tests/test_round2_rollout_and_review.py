"""Unit and integration tests for R11 Round-2 rollout, 24-case dev eval, and review packet builder.

All tests execute on CPU using explicit synthetic fixtures (plus read-only checks on certified
cohorts when present); no GPU execution or model quality claim is asserted here.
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
import zipfile

import pytest

from scripts import build_round2_review_packet as r2_build
from scripts import execute_round2_rollout as r2_exec
from scripts import prepare_round2_rollout as r2_prep
from telemetry_reasoning.eval.review import canonical, digest, fingerprint, loads
from telemetry_reasoning.models import training_qualification as qualification
from telemetry_reasoning.models.adapters import verify_adapter
from telemetry_reasoning.models.llm import LLMConfig, parse_response, response_normalization
from telemetry_reasoning.models.prompts import build_prompt
from telemetry_reasoning.schemas import Task
from telemetry_reasoning.sim.dataset_certification import inventory_sha256

from test_adapters import adapter, rebind  # noqa: F401
from test_dpo_pilot_runner import kernel
from test_training_data import tree_for
from test_verify_dpo_pilot import archive_for, read, write

ROOT = Path(__file__).resolve().parents[1]


def test_r11_plan_runs_only_kernel_train_rollout_and_matched_dev_arms(tmp_path):
    stages = r2_exec.build_plan(tmp_path, "/fixture/python")
    names = [s["name"] for s in stages]
    assert names == [
        "kernel",
        "train-rollout-pick_up_object",
        "train-rollout-transport_object",
        "dev-control-pick_up_object",
        "dev-control-transport_object",
        "dev-after-pick_up_object",
        "dev-after-transport_object",
    ]
    assert not any("training" in n or "qualification" in n for n in names)
    expected_spec = str(tmp_path.resolve() / "inputs/adapter/adapter_spec.json")
    for stage in stages[1:3]:
        assert stage["argv"][stage["argv"].index("--adapter-spec") + 1] == expected_spec
        assert stage["argv"][stage["argv"].index("--adapter-condition") + 1] == "enabled"
        assert "inputs/train-rollout/" in stage["argv"][stage["argv"].index("--bt-dir") + 1]
    for stage in stages[3:5]:
        assert stage["argv"][stage["argv"].index("--adapter-condition") + 1] == "disabled"
        assert "inputs/dev-eval/" in stage["argv"][stage["argv"].index("--bt-dir") + 1]
    for stage in stages[5:7]:
        assert stage["argv"][stage["argv"].index("--adapter-condition") + 1] == "enabled"
        assert "inputs/dev-eval/" in stage["argv"][stage["argv"].index("--bt-dir") + 1]


def test_r11_validate_inference_loaded_enforces_weights_tokenizer_and_placement(tmp_path):
    arm = tmp_path / "train-rollout/pick_up_object"
    arm.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="no run_manifest.json"):
        r2_exec.validate_inference_loaded(arm, "train-rollout-pick_up_object")
    write(arm / "run_manifest.json", {"backend_provenance": {"weights_loaded": False, "tokenizer_loaded": True}})
    with pytest.raises(RuntimeError, match="failed to load HF model weights/tokenizer"):
        r2_exec.validate_inference_loaded(arm, "train-rollout-pick_up_object")
    write(arm / "run_manifest.json", {
        "backend_provenance": {
            "weights_loaded": True, "tokenizer_loaded": True,
            "device_placement": {"validated": True},
        },
        "n_inputs": 4, "n_predictions": 4, "n_completions": 4,
        "status_counts": {"ok": 4}, "execution": {"all_requests_validated": True},
    })
    summary = r2_exec.validate_inference_loaded(arm, "train-rollout-pick_up_object")
    assert summary["status_counts"] == {"ok": 4}


@pytest.mark.parametrize("status,expected", [
    ("completed", 0),
    ("completed_with_generation_errors", 1),
])
def test_r11_cli_exit_codes(tmp_path, monkeypatch, status, expected):
    monkeypatch.setattr(r2_exec, "execute", lambda root: {
        "status": status, "retraining_performed": False, "test_data_used": False,
    })
    assert r2_exec.main(["--job-root", str(tmp_path), "--run"]) == expected


def test_r11_frozen_entrypoints_write_no_bytecode(tmp_path):
    frozen = tmp_path / "source"
    for name in ("src", "scripts", "configs"):
        shutil.copytree(ROOT / name, frozen / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    env = {**os.environ, "PYTHONPATH": str(frozen / "src"), "PYTHONNOUSERSITE": "1"}
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    env.pop("PYTHONPYCACHEPREFIX", None)
    for script in ("execute_round2_rollout.py", "prepare_round2_rollout.py", "build_round2_review_packet.py"):
        result = subprocess.run(
            [sys.executable, str(frozen / "scripts" / script), "--help"],
            env=env, cwd=frozen, capture_output=True, text=True, timeout=20,
        )
        assert result.returncode == 0, result.stderr
        assert not list(frozen.rglob("__pycache__"))
        assert not list(frozen.rglob("*.pyc"))


@pytest.mark.parametrize("failure,expected", [("", 0), ("rollout", 2), ("timeout", 124), ("pip", 3)])
def test_r11_shell_runner_reuses_env_enforces_allocator_and_packages_return(tmp_path, failure, expected):
    for command in ("bash", "tar", "sha256sum"):
        if not shutil.which(command):
            pytest.skip(command + " required")
    home = tmp_path / "home"
    job = tmp_path / "dpo-round2-rollout-20261125-r11"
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
if args and args[0] == 'scripts/execute_round2_rollout.py':
    root = pathlib.Path(args[args.index('--job-root') + 1])
    (root / 'results/rollout_run.json').write_text(json.dumps({'status': 'explicit_fixture_only'}))
    if os.environ['FIXTURE_FAILURE'] == 'rollout':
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
    cmd = ["bash", str(ROOT / "scripts/run_round2_rollout.sh"), "--reuse-training-env", str(py.parent.parent)]
    result = subprocess.run(cmd, cwd=job, env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode == expected, result.stderr
    rows = [json.loads(line) for line in calls.read_text().splitlines()]
    assert all(r["allocator"] == {
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        "PYTORCH_CUDA_ALLOC_CONF": None,
        "PYTORCH_NO_CUDA_MEMORY_CACHING": None,
    } for r in rows)
    archive = home / "CMSC723/dpo-round2-rollout-results-20261125-r11.tar.gz"
    with tarfile.open(archive) as tar:
        receipt = json.load(tar.extractfile("results/runner_exit.json"))
        assert receipt["script_exit_code"] == expected
        assert receipt["input_hash_recheck_exit_code"] == 0
        assert receipt["hard_limit_seconds"] == 5400
        if failure != "pip":
            assert json.load(tar.extractfile("results/rollout_exit.json"))["rollout_exit_code"] == expected
    before = archive.read_bytes()
    again = subprocess.run(cmd, cwd=job, env=env, capture_output=True, timeout=20)
    assert again.returncode != 0 and archive.read_bytes() == before


def _write_arm_outputs(
    arm_dir: Path,
    bt_dir: Path,
    rows: list[dict],
    cfg: LLMConfig,
    verified_adapter,
    condition: str,
    *,
    mode_override: dict[str, str] | None = None,
    abstain_ids: set[str] | None = None,
) -> None:
    arm_dir.mkdir(parents=True, exist_ok=True)
    preds, comps, reqs = [], [], []
    for row in sorted(rows, key=lambda r: r["pair_id"]):
        pid = row["pair_id"]
        tree = read(bt_dir / row["task"] / "bt" / f"pair_{pid}_bt.json")
        from telemetry_reasoning.schemas import PairedBehaviorTree
        ptree = PairedBehaviorTree.model_validate(tree)
        prompt = build_prompt(ptree, "main", serialization=cfg.prompt_serialization)
        if abstain_ids and pid in abstain_ids:
            payload = {
                "predicted_failure_mode": None,
                "predicted_subtask": None,
                "explanation": "Fixture abstention.",
                "evidence": [],
                "status": "abstain",
            }
        else:
            node = next(n for n in prompt.payload["subtasks"] if n["failure_samples"])
            sample = node["failure_samples"][0]
            mode = (mode_override or {}).get(pid, ptree.metadata.failure_mode.value)
            payload = {
                "predicted_failure_mode": mode,
                "predicted_subtask": node["subtask"],
                "explanation": "Synthetic CPU fixture rollout for testing Round-2 pipeline.",
                "evidence": [{
                    "subtask": node["subtask"], "timestamp": sample["timestamp"],
                    "feature": "ee_pos", "value": sample["ee_pos"],
                }],
                "status": "ok",
            }
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        parsed = parse_response(text, prompt, pid, "hf", response_policy=cfg.response_policy)
        comp_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        preds.append(parsed)
        comps.append({
            "pair_id": pid, "model_variant": "main", "backend": "hf",
            "messages": prompt.messages, "prompt_sha256": prompt.prompt_sha256,
            "text": text, "completion_sha256": comp_sha,
            "response_normalization": response_normalization(text, cfg.response_policy),
            "status": parsed["status"], "input_tokens": row["input_tokens"],
            "output_tokens": 32, "token_count_method": "tokenizer", "finish_reason": "eos",
        })
        reqs.append({
            "pair_id": pid, "model_variant": "main",
            "prompt_sha256": prompt.prompt_sha256, "template_sha256": prompt.template_sha256,
            "status": parsed["status"], "input_tokens": row["input_tokens"],
            "output_tokens": 32, "token_count_method": "tokenizer",
            "completion_sha256": comp_sha, "finish_reason": "eos",
        })
    pred_path = arm_dir / "main.jsonl"
    comp_path = arm_dir / "completions.jsonl"
    pred_path.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in preds), encoding="utf-8")
    comp_path.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in comps), encoding="utf-8")
    write(arm_dir / "run_manifest.json", {
        "schema_version": 2,
        "backend": "hf",
        "synthetic": False,
        "variants": ["main"],
        "config": cfg.model_dump(mode="json"),
        "config_sha256": digest(cfg.model_dump(mode="json")),
        "response_policy": cfg.response_policy,
        "requests": reqs,
        "n_inputs": len(rows),
        "n_predictions": len(preds),
        "n_completions": len(comps),
        "prediction_files": {"main": "main.jsonl"},
        "completion_file": "completions.jsonl",
        "manifest_file": "run_manifest.json",
        "experiment_condition": {"condition_version": 1, "name": condition, "variants": ["main"]},
        "backend_provenance": {
            "weights_loaded": True, "tokenizer_loaded": True,
            "effective_quantization": {
                "load_in_4bit": True, "quant_type": "nf4",
                "use_double_quant": True, "compute_dtype": "bfloat16",
            },
            "device_placement": {"validated": True},
            "adapter": {"condition": condition, "verified": True, **verified_adapter.provenance()},
        },
        "artifacts": [
            {"kind": "predictions", "model_variant": "main", "path": "main.jsonl",
             "sha256": fingerprint(pred_path)["sha256"], "size_bytes": pred_path.stat().st_size, "n_records": len(preds)},
            {"kind": "completions", "path": "completions.jsonl",
             "sha256": fingerprint(comp_path)["sha256"], "size_bytes": comp_path.stat().st_size, "n_records": len(comps)},
        ],
    })


def test_round2_package_and_build_review_packet_full_cpu_roundtrip(tmp_path, adapter, monkeypatch):
    """End-to-end CPU round-trip: select cohorts -> package R11 -> simulate return -> verify + build HTML workbook."""
    cfg = LLMConfig(
        quantization="bnb_nf4_bf16_v1", prompt_serialization="telemetry_columnar_v1",
        decoding_constraint="observed_json_v2", context_window_tokens=49152, max_new_tokens=2048,
    )
    bt_root = tmp_path / "bts"
    splits: dict[str, list[dict]] = {"train": [], "dev": [], "test": []}
    files: dict[str, dict] = {}
    train_budget_rows: list[dict] = []
    dev_budget_rows: list[dict] = []
    r09_pairs: list[dict] = []

    def add_pair(task: Task, pid: str, split: str, ic: str, offset: float, in_r09: bool = False):
        tree = tree_for(task, pid)
        # Perturb one sample slightly per unique pair so every pair has a distinct prompt_sha256.
        tree.subtasks[0].failure_samples[0].ee_pos[0] += offset
        bt_path = bt_root / task.value / "enriched-bt" / f"pair_{pid}_bt.json"
        bt_path.parent.mkdir(parents=True, exist_ok=True)
        bt_path.write_text(tree.model_dump_json(indent=2) + "\n", encoding="utf-8")
        prompt = build_prompt(tree, "main", serialization="telemetry_columnar_v1")
        row = {
            "task": task.value, "pair_id": pid, "initial_condition_id": ic,
            "failure_mode": tree.metadata.failure_mode.value,
            "success_file": f"{task.value}/success/{pid}.csv",
            "failure_file": f"{task.value}/failure/{pid}.csv",
        }
        splits[split].append(row)
        for field in ("success_file", "failure_file"):
            files[row[field]] = {"sha256": "0" * 64, "size_bytes": 0}
        b_row = {
            "task": task.value, "pair_id": pid, "model_variant": "main",
            "input_tokens": 40, "prompt_sha256": prompt.prompt_sha256,
        }
        if split == "train":
            train_budget_rows.append(b_row)
        else:
            dev_budget_rows.append(b_row)
        if in_r09:
            r09_pairs.append({
                "task": task.value, "pair_id": pid, "split": split,
                "initial_condition_id": ic, "input_tokens": 40, "prompt_sha256": prompt.prompt_sha256,
            })

    # R09 existing pairs (1 train + 1 dev per task) + brand-new Round-2 train & dev pairs.
    for idx, task in enumerate(Task):
        add_pair(task, "0001", "train", f"{10 + idx}", 0.001, in_r09=True)
        add_pair(task, "0002", "train", f"{20 + idx}", 0.002, in_r09=False)
        add_pair(task, "0003", "train", f"{30 + idx}", 0.003, in_r09=False)
        add_pair(task, "0101", "dev", f"{40 + idx}", 0.004, in_r09=True)
        add_pair(task, "0102", "dev", f"{50 + idx}", 0.005, in_r09=False)

    manifest_path = tmp_path / "dataset_manifest.json"
    write(manifest_path, {
        "manifest_version": 2, "release_status": "certified", "hash_algorithm": "sha256",
        "files": files, "source_inventory_sha256": inventory_sha256(files),
        "splits": {
            "split_unit": "initial_condition_id",
            "splits": splits,
            "condition_assignments": {
                t.value: {
                    s: sorted({r["initial_condition_id"] for r in splits[s] if r["task"] == t.value})
                    for s in ("train", "dev", "test")
                }
                for t in Task
            },
        },
    })
    train_budget = tmp_path / "train-budget.json"
    dev_budget = tmp_path / "dev-budget.json"
    r09_cohort = tmp_path / "r09-cohort.json"
    write(train_budget, {"rows": train_budget_rows})
    write(dev_budget, {"rows": dev_budget_rows})
    write(r09_cohort, {
        "dataset_manifest_sha256": fingerprint(manifest_path)["sha256"],
        "pairs": r09_pairs,
    })

    # Rebind fixture adapter to exact pinned inference config & tokenizer lock.
    lock = read(ROOT / "configs/tokenizer-llama31.json")
    sample_tree = tree_for(Task.PICK_UP_OBJECT, "0001")
    tmpl_sha = build_prompt(sample_tree, "main", serialization="telemetry_columnar_v1").template_sha256
    compat = adapter["expected"]
    compat.update(
        base_model_id=cfg.model_id, base_revision=cfg.revision,
        tokenizer_id=cfg.model_id, tokenizer_revision=cfg.revision,
        dtype="bfloat16", quantization=cfg.quantization,
        tokenizer_inventory_sha256=digest(lock["files"]),
        output_protocol=cfg.decoding_constraint, prompt_template_sha256=tmpl_sha,
    )
    adapter["spec"].update(compat, bitsandbytes_version=qualification.QLORA_PINS["bitsandbytes"])
    adapter["config"].update(base_model_name_or_path=cfg.model_id, revision=cfg.revision)
    adapter["receipt"]["adapter_compatibility"] = copy.deepcopy(compat)
    rebind(adapter, receipt=True, config=True)
    recovered_dir = tmp_path / "recovered"
    shutil.copytree(adapter["root"], recovered_dir / "package")

    train_quotas = {("pick_up_object", "position_error"): 2, ("transport_object", "position_error"): 2}
    dev_review_quotas = {("pick_up_object", "position_error"): 1, ("transport_object", "position_error"): 1}

    transfer_out = tmp_path / "dpo-round2-rollout-20261125-r11"
    packaged = r2_prep.package_round2_rollout(
        root=ROOT,
        manifest_path=manifest_path,
        train_budget_path=train_budget,
        dev_budget_path=dev_budget,
        r09_cohort_path=r09_cohort,
        bt_dir=bt_root,
        recovered_dir=recovered_dir,
        output_dir=transfer_out,
        train_quotas=train_quotas,
        dev_review_quotas=dev_review_quotas,
    )
    assert packaged["status"] == "verified_fresh_extraction"
    assert packaged["counts"]["train_rollout"] == 4
    assert packaged["counts"]["dev_eval_unique"] == 4
    assert packaged["counts"]["dev_review_subset"] == 2
    job = transfer_out / transfer_out.name
    rollout_cohort = read(job / "inputs/rollout_cohort.json")
    verified_adapter = verify_adapter(job / "inputs/adapter/adapter_spec.json", expected=compat)

    # Simulate returned Alienware results (with 1 dev improvement: abstain -> ok!).
    returned = tmp_path / "returned/results"
    for task in ("pick_up_object", "transport_object"):
        t_rows = [r for r in rollout_cohort["train_rollout_pairs"] if r["task"] == task]
        d_rows = [r for r in rollout_cohort["dev_eval_pairs"] if r["task"] == task]
        _write_arm_outputs(returned / "train-rollout" / task, job / "inputs/train-rollout", t_rows, cfg, verified_adapter, "adapter_enabled")
        _write_arm_outputs(returned / "dev-control" / task, job / "inputs/dev-eval", d_rows, cfg, verified_adapter, "adapter_disabled",
                           abstain_ids={"0101"} if task == "pick_up_object" else set())
        _write_arm_outputs(returned / "dev-after" / task, job / "inputs/dev-eval", d_rows, cfg, verified_adapter, "adapter_enabled")

    write(returned / "kernel-report.json", kernel())
    write(returned / "runner_exit.json", {"script_exit_code": 0, "input_hash_recheck_exit_code": 0, "hard_limit_seconds": 5400})
    write(returned / "rollout_exit.json", {"rollout_exit_code": 0, "log_exit_code": 0})
    write(returned / "environment.json", {
        "allocator": {"effective": r2_build.ALLOCATOR_ENV},
        "package_versions": qualification.QLORA_PINS,
        "package_installation": "not_attempted",
    })
    stages = []
    for stage in r2_exec.build_plan(job, "/home/unit/r06/.venv-training/bin/python"):
        log = returned / (stage["name"] + ".log")
        log.write_text("Fixture log.\n")
        stages.append({**stage, "exit_code": 0, "log": fingerprint(log)})
    write(returned / "rollout_run.json", {
        "schema_version": 1,
        "kind": "round2_on_policy_rollout_and_dev_eval",
        "status": "completed",
        "stages": stages,
        "retraining_performed": False,
        "adapter": verified_adapter.provenance(),
        "adapter_spec": fingerprint(job / "inputs/adapter/adapter_spec.json"),
        "kernel_report": fingerprint(returned / "kernel-report.json"),
        "test_data_used": False,
    })
    return_archive = archive_for(tmp_path, returned)

    # Stub load_cpu_tokenizer for unit test without requiring local HF tokenizer files.
    class FakeTokenizer:
        eos_token_id = 128009

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            return "PROMPT" if add_generation_prompt else "PROMPT|COMP"

        def __call__(self, text, add_special_tokens=False):
            if text == "PROMPT":
                return {"input_ids": list(range(40))}
            return {"input_ids": list(range(40)) + [101, 102, self.eos_token_id]}

    monkeypatch.setattr(r2_build, "load_cpu_tokenizer", lambda d: (FakeTokenizer(), {"fixture": True}))

    out_dir = tmp_path / "round2-verified"
    report = r2_build.verify_and_build(
        job_root=job,
        results=returned,
        return_archive=return_archive,
        bt_dir=bt_root,
        manifest_path=manifest_path,
        tokenizer_dir=tmp_path,
        review_guidance=ROOT / "docs/preference-round2-review-guide-20261125.md",
        output_dir=out_dir,
    )
    assert report["status"] == "verified_and_review_packet_ready"
    assert report["dev_comparison_summary"]["before_joint_accuracy"] == pytest.approx(0.75)
    assert report["dev_comparison_summary"]["after_joint_accuracy"] == pytest.approx(1.0)
    assert report["dev_comparison_summary"]["paired_joint_changes"] == {"improved": 1, "unchanged": 3}
    assert report["review_packet"]["counts"] == {"train": 4, "dev": 2}
    assert (out_dir / "dev-comparison/report.md").is_file()
    assert (out_dir / "review-packet/workbooks/workbook.html").is_file()

    # Confirm packet passes verify_packet() at its final published path (ready for import).
    from telemetry_reasoning.eval.review import verify_packet
    verified_pkt = verify_packet(out_dir / "review-packet/packet", "preference_review")
    assert verified_pkt["packet_id"] == report["review_packet"]["packet_id"]
    assert verified_pkt["rows"] == {"train": 4, "dev": 2}

    # Confirm reviewer-packet.zip contains ONLY reviewer-visible files (never private_key.jsonl).
    zip_path = out_dir / "review-packet/reviewer-packet.zip"
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        assert names == {
            "workbook.html", "workbook.md", "REVIEW_INSTRUCTIONS.md",
            "completed-reviews/README.txt", "packet_id.txt",
        }
        assert "private_key.jsonl" not in names

    # Confirm tamper refusal leaves no partial output directory.
    (returned / "kernel.log").write_text("tampered\n")
    bad_out = tmp_path / "bad-out"
    with pytest.raises(ValueError, match="stage log"):
        r2_build.verify_and_build(
            job_root=job,
            results=returned,
            bt_dir=bt_root,
            manifest_path=manifest_path,
            tokenizer_dir=tmp_path,
            review_guidance=ROOT / "docs/preference-round2-review-guide-20261125.md",
            output_dir=bad_out,
        )
    assert not bad_out.exists()
