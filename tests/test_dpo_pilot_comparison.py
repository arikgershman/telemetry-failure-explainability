"""Synthetic saved-run fixtures test accounting, never real DPO effectiveness."""

from __future__ import annotations

import copy
import hashlib
import importlib.abc
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import compare_dpo_pilot as pilot
from telemetry_reasoning.eval.review import check_sources, digest
from telemetry_reasoning.models import llm
from telemetry_reasoning.models.adapters import verify_adapter
from telemetry_reasoning.models.prompts import build_prompt
from telemetry_reasoning.schemas import Task
from telemetry_reasoning.sim.dataset_certification import inventory_sha256

from test_adapters import adapter, rebind  # noqa: F401
from test_training_data import tree_for


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def read(path):
    return json.loads(path.read_text())


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def refresh(case, arm, task, name, rows):
    directory = case[arm] / task
    path = directory / name
    path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
    manifest = read(directory / "run_manifest.json")
    entry = next(item for item in manifest["artifacts"] if item["path"] == name)
    entry.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), size_bytes=path.stat().st_size,
                 n_records=len(rows))
    write(directory / "run_manifest.json", manifest)


@pytest.fixture
def case(tmp_path, monkeypatch, adapter):
    """Actual strict adapter verification; inference is an explicit CPU test double."""
    config = llm.LLMConfig(quantization="bnb_nf4_bf16_v1", prompt_serialization="telemetry_columnar_v1",
        decoding_constraint="observed_json_v2", max_new_tokens=512, context_window_tokens=49152)
    root = tmp_path / "evaluation"
    selected, splits, files, trees = [], {"train": [], "dev": [], "test": []}, {}, {}
    for task in Task:
        tree = tree_for(task, "dev-pair")
        trees[task.value] = tree
        bt = root / task.value / "bt"
        bt.mkdir(parents=True)
        (bt / "pair_dev-pair_bt.json").write_text(tree.model_dump_json(indent=2) + "\n")
        for split in ("train", "dev"):
            pair_id = split + "-pair"
            condition = split + "-group"
            row = {"task": task.value, "pair_id": pair_id, "initial_condition_id": condition,
                "failure_mode": "position_error", "success_file": f"{task.value}/success/{pair_id}.csv",
                "failure_file": f"{task.value}/failure/{pair_id}.csv"}
            splits[split].append(row)
            for field in ("success_file", "failure_file"):
                files[row[field]] = {"sha256": "0" * 64, "size_bytes": 0}
            selected.append({"task": task.value, "pair_id": pair_id, "split": split,
                "initial_condition_id": condition, "input_tokens": 32,
                "prompt_sha256": build_prompt(tree, "main", serialization=config.prompt_serialization).prompt_sha256
                    if split == "dev" else "a" * 64})
    dataset = {"manifest_version": 2, "hash_algorithm": "sha256", "files": files,
        "source_inventory_sha256": inventory_sha256(files), "splits": {"split_unit": "initial_condition_id",
            "splits": splits, "condition_assignments": {task.value: {"train": ["train-group"],
                "dev": ["dev-group"], "test": []} for task in Task}}}
    manifest = tmp_path / "dataset_manifest.json"
    write(manifest, dataset)
    cohort = tmp_path / "cohort.json"
    write(cohort, {"dataset_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "synthetic": False, "test_data_used": False, "counts": {"train": 2, "dev": 2}, "pairs": selected})
    lock = read(pilot.ROOT / "configs/tokenizer-llama31.json")
    compatibility = adapter["expected"]
    compatibility.update(base_model_id=config.model_id, base_revision=config.revision,
        tokenizer_id=config.model_id, tokenizer_revision=config.revision, dtype="bfloat16",
        quantization=config.quantization, tokenizer_inventory_sha256=digest(lock["files"]),
        output_protocol=config.decoding_constraint, prompt_template_sha256=build_prompt(
            next(iter(trees.values())), "main", serialization=config.prompt_serialization).template_sha256)
    adapter["spec"].update(compatibility, bitsandbytes_version="0.49.2")
    adapter["config"].update(base_model_name_or_path=config.model_id, revision=config.revision)
    adapter["receipt"]["adapter_compatibility"] = copy.deepcopy(compatibility)
    receipt_rows = []
    template = adapter["receipt"]["selected_records"][0]
    for row in selected:
        record = {**copy.deepcopy(template), **{name: row[name] for name in (
            "task", "pair_id", "initial_condition_id", "split", "prompt_sha256")}}
        record["preference_provenance"].update(annotation_id=f"unit-fixture-{row['task']}-{row['split']}",
            prompt_sha256=row["prompt_sha256"])
        receipt_rows.append(record)
    adapter["receipt"].update(selected_records=receipt_rows, rows={"train": 2, "dev": 2})
    rebind(adapter, receipt=True, config=True)
    verified = verify_adapter(adapter["path"], expected=adapter["expected"])
    outcomes = {arm: {task.value: "good" for task in Task} for arm in ("before", "after", "pretraining")}
    result = {"before_dir": tmp_path / "before", "after_dir": tmp_path / "after", "bt_dir": root,
        "manifest": manifest, "cohort": cohort, "adapter_spec": adapter["path"],
        "output_dir": tmp_path / "comparison", "pretraining_dir": tmp_path / "pretraining",
        "before": tmp_path / "before", "after": tmp_path / "after", "pretraining": tmp_path / "pretraining",
        "trees": trees, "outcomes": outcomes, "adapter": adapter}

    class FakeHF:
        name = "hf"
        token_count_method = "tokenizer"

        def __init__(self, config, *, adapter_spec=None, adapter_enabled=True):
            self.config = config
            self.arm = "pretraining" if adapter_spec is None else "after" if adapter_enabled else "before"

        def count_tokens(self, prompt):
            return 32

        def generate(self, prompt):
            task = prompt.payload["task"]
            outcome = outcomes[self.arm][task]
            if outcome == "generation_error":
                raise RuntimeError("Explicit synthetic GPU failure fixture")
            if outcome == "invalid":
                text = "{invalid-json"
            elif outcome == "abstain":
                text = json.dumps({"predicted_failure_mode": None, "predicted_subtask": None,
                    "status": "abstain", "explanation": "Fixture uncertainty only.", "evidence": []})
            else:
                node = next(node for node in prompt.payload["subtasks"] if node["failure_samples"])
                row = node["failure_samples"][0]
                text = json.dumps({"predicted_failure_mode": "position_error" if outcome != "wrong" else "orientation_error",
                    "predicted_subtask": node["subtask"], "status": "ok",
                    "explanation": "Synthetic fixture diagnosis; no real execution or quality claim.",
                    "evidence": [{"subtask": node["subtask"], "timestamp": row["timestamp"],
                        "feature": "gripper_force", "value": row["gripper_force"]}]})
            return llm.Generation(text=text, input_tokens=32, output_tokens=32,
                                  finish_reason="length" if outcome == "truncated" else "eos")

        def provenance(self):
            value = {"implementation": "explicit_cpu_fixture", "execution_policy": llm.execution_policy(config),
                "weights_loaded": True, "tokenizer_loaded": True, "device": config.device, "dtype": config.dtype,
                "batch_size": config.batch_size, "quantization": config.quantization,
                "effective_quantization": {"load_in_4bit": True, "quant_type": "nf4", "use_double_quant": True,
                    "compute_dtype": "bfloat16"}, "device_map": {"": "cuda:0"}, "runtime": {"fixture": "no model runtime imported"},
                "model": {"id": config.model_id, "requested_revision": config.revision, "resolved_revision": config.revision},
                "tokenizer": {"id": config.model_id, "requested_revision": config.revision, "resolved_revision": config.revision,
                    "chat_template_sha256": compatibility["chat_template_sha256"], "padding_side": "left", "pad_token_id": 128001},
                "native_context_window_tokens": 131072}
            if self.arm != "pretraining":
                value["adapter"] = {"condition": "adapter_enabled" if self.arm == "after" else "adapter_disabled",
                                    "verified": True, **verified.provenance()}
            return value

    monkeypatch.setattr(pilot.run_llm, "HFBackend", FakeHF)
    config_path = tmp_path / "inference.yaml"
    import yaml
    config_path.write_text(yaml.safe_dump({"llm": config.model_dump(mode="json")}))

    def generate():
        for arm in outcomes:
            for task in Task:
                destination = result[arm] / task.value
                if destination.exists():
                    import shutil
                    shutil.rmtree(destination)
                args = ["--bt-dir", str(root / task.value / "bt"), "--config", str(config_path),
                    "--variants", "main", "--backend", "hf", "--output-dir", str(destination)]
                if arm != "pretraining":
                    args += ["--adapter-spec", str(adapter["path"]), "--adapter-condition", "enabled" if arm == "after" else "disabled"]
                assert pilot.run_llm.main(args) in (0, 1)
    result["generate"] = generate
    generate()
    return result


def compare(case, **kwargs):
    names = ("before_dir", "after_dir", "bt_dir", "manifest", "cohort", "adapter_spec", "output_dir", "pretraining_dir")
    return pilot.compare_dpo_pilot(**{**{name: case[name] for name in names}, **kwargs})


def test_matched_before_after_and_original_base_are_verified_without_model_import(case):
    before = {path: path.read_bytes() for path in case["before"].rglob("*") if path.is_file()}
    blocked = {"torch", "transformers", "peft", "bitsandbytes", "huggingface_hub"}

    class Block(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split(".")[0] in blocked:
                raise AssertionError("Comparison imported a model runtime")
    blocker = Block()
    sys.meta_path.insert(0, blocker)
    try:
        report = compare(case)
    finally:
        sys.meta_path.remove(blocker)
    assert report["status"] == "compared"
    assert report["comparison_valid"] is True
    assert report["n_pairs"] == report["n_groups"] == 2
    assert report["summary"]["before"]["diagnosis"]["joint_accuracy"] == 1.0
    assert report["summary"]["after"]["evidence"]["support_rate"] == 1.0
    assert report["after_minus_before"]["joint_accuracy"] == 0
    assert report["pretraining_baseline_check"]["identical_and_complete"] is True
    assert report["preference_loss"]["computed"] is False
    assert report["statistical_improvement_established"] is False
    assert report["explanation_quality_improvement_established"] is False
    check_sources(report["sources"])
    assert all(path.read_bytes() == data for path, data in before.items())
    assert read(case["output_dir"] / "comparison.json") == report
    assert len(records(case["output_dir"] / "per_item.jsonl")) == 2
    assert report["artifacts"]["per_item.jsonl"]["sha256"] == hashlib.sha256(
        (case["output_dir"] / "per_item.jsonl").read_bytes()).hexdigest()
    assert "causal correctness" in (case["output_dir"] / "report.md").read_text()


def test_full_denominator_and_both_improvement_and_regression_are_visible(case):
    pickup, transport = (task.value for task in Task)
    case["outcomes"]["before"][pickup] = case["outcomes"]["pretraining"][pickup] = "wrong"
    case["outcomes"]["after"][transport] = "abstain"
    case["generate"]()
    report = compare(case)
    assert report["summary"]["before"]["diagnosis"]["joint_accuracy"] == .5
    assert report["summary"]["after"]["diagnosis"]["joint_accuracy"] == .5
    assert report["summary"]["after"]["diagnosis"]["coverage"] == .5
    assert report["paired_changes"]["joint"] == {"improved": 1, "regressed": 1}
    assert report["after_minus_before"]["joint_accuracy"] == 0
    rows = records(case["output_dir"] / "per_item.jsonl")
    assert rows[1]["after"]["prediction"]["status"] == "abstain"


@pytest.mark.parametrize("outcome", ["invalid", "generation_error", "truncated"])
def test_response_generation_and_non_eos_errors_remain_in_denominator(case, outcome):
    task = Task.PICK_UP_OBJECT.value
    case["outcomes"]["after"][task] = outcome
    case["generate"]()
    report = compare(case)
    assert report["status"] == "compared_with_generation_errors"
    assert report["comparison_valid"] is True
    assert report["summary"]["after"]["diagnosis"]["n_error"] == 1
    assert report["summary"]["after"]["diagnosis"]["joint_accuracy"] == .5
    assert report["after_minus_before"]["joint_accuracy"] == -.5
    row = next(row for row in records(case["output_dir"] / "per_item.jsonl") if row["task"] == task)
    assert row["changes"]["joint"] == "regressed"
    if outcome == "generation_error":
        assert row["after"]["raw_completion_sha256"] is None
        assert row["after"]["generation_error"]["error_type"] == "RuntimeError"
    elif outcome == "truncated":
        assert row["after"]["prediction"]["status"] == "ok"
        assert row["after"]["scored_status"] == "error"


def test_original_base_drift_is_not_silently_attributed_to_dpo(case):
    case["outcomes"]["pretraining"][Task.PICK_UP_OBJECT.value] = "wrong"
    case["generate"]()
    report = compare(case)
    assert report["status"] == "baseline_drift"
    assert report["comparison_valid"] is False
    assert report["pretraining_baseline_check"]["identical_and_complete"] is False
    assert "FAILED: baseline drift" in (case["output_dir"] / "report.md").read_text()


@pytest.mark.parametrize("field,value", [
    ("quantization", "none"), ("dtype", "float16"), ("seed", 42),
    ("revision", "b" * 40), ("max_new_tokens", 256), ("prompt_serialization", "legacy_json_v1"),
])
def test_precision_model_tokenizer_prompt_and_decoding_drift_refused(case, field, value):
    path = case["after"] / Task.PICK_UP_OBJECT.value / "run_manifest.json"
    manifest = read(path)
    manifest["config"][field] = value
    manifest["config_sha256"] = digest(manifest["config"])
    write(path, manifest)
    with pytest.raises(ValueError):
        compare(case)
    assert not case["output_dir"].exists()


@pytest.mark.parametrize("field,value", [
    ("effective_quantization", {"load_in_4bit": False}),
    ("tokenizer", {"id": "foreign/tokenizer"}), ("runtime", {"fixture": "drift"}),
])
def test_actual_runtime_drift_refused(case, field, value):
    path = case["after"] / Task.PICK_UP_OBJECT.value / "run_manifest.json"
    manifest = read(path)
    manifest["backend_provenance"][field] = value
    write(path, manifest)
    with pytest.raises(ValueError, match="runtime|tokenizer"):
        compare(case)


def test_wrong_adapter_condition_refused(case):
    path = case["before"] / Task.PICK_UP_OBJECT.value / "run_manifest.json"
    manifest = read(path)
    manifest["backend_provenance"]["adapter"]["condition"] = "adapter_enabled"
    write(path, manifest)
    with pytest.raises(ValueError, match="adapter condition"):
        compare(case)


def test_saved_completion_prompt_tampering_refused_even_when_inventory_rebound(case):
    task = Task.PICK_UP_OBJECT.value
    rows = records(case["after"] / task / "completions.jsonl")
    rows[0]["messages"][1]["content"] += "changed prompt"
    refresh(case, "after", task, "completions.jsonl", rows)
    with pytest.raises(ValueError, match="messages"):
        compare(case)


def test_unpaired_or_duplicate_prediction_cannot_disappear(case):
    task = Task.PICK_UP_OBJECT.value
    rows = records(case["after"] / task / "main.jsonl")
    refresh(case, "after", task, "main.jsonl", rows + rows)
    with pytest.raises(ValueError, match="duplicate"):
        compare(case)


def test_exact_declared_dev_coverage_refuses_missing_bt_and_train_inputs(case):
    task = Task.PICK_UP_OBJECT.value
    path = case["bt_dir"] / task / "bt/pair_dev-pair_bt.json"
    tree = case["trees"][task].model_copy(update={"metadata": case["trees"][task].metadata.model_copy(update={"pair_id": "train-pair"})})
    path.unlink()
    (path.parent / "pair_train-pair_bt.json").write_text(tree.model_dump_json())
    with pytest.raises(ValueError, match="exact declared dev"):
        compare(case)


def test_test_split_relabel_and_manifest_drift_refused(case):
    data = read(case["cohort"])
    data["pairs"][1]["split"] = "test"
    write(case["cohort"], data)
    with pytest.raises(ValueError, match="split"):
        compare(case)
    data["pairs"][1]["split"] = "dev"
    data["dataset_manifest_sha256"] = "f" * 64
    write(case["cohort"], data)
    with pytest.raises(ValueError, match="exact original"):
        compare(case)


def test_saved_prediction_must_reproduce_from_raw_text(case):
    task = Task.PICK_UP_OBJECT.value
    rows = records(case["after"] / task / "main.jsonl")
    rows[0]["explanation"] = "A different claimed output"
    refresh(case, "after", task, "main.jsonl", rows)
    with pytest.raises(ValueError, match="reproduce"):
        compare(case)


def test_comparison_cli_starts_with_project_src_only():
    import os
    env = {**os.environ, "PYTHONPATH": str(pilot.ROOT / "src")}
    completed = subprocess.run([sys.executable, str(pilot.ROOT / "scripts/compare_dpo_pilot.py"), "--help"],
        env=env, cwd=pilot.ROOT, capture_output=True, text=True, timeout=15)
    assert completed.returncode == 0, completed.stderr
    assert "--pretraining-dir" in completed.stdout


def test_comparison_preserves_fresh_output_and_reports_cli_baseline_failure(case):
    args = []
    for key in ("before_dir", "after_dir", "bt_dir", "manifest", "cohort", "adapter_spec", "output_dir", "pretraining_dir"):
        args += ["--" + key.replace("_", "-"), str(case[key])]
    case["outcomes"]["pretraining"][Task.PICK_UP_OBJECT.value] = "wrong"
    case["generate"]()
    assert pilot.main(args) == 1
    assert pilot.main(args) == 2
