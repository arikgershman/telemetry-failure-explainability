"""A blinded evaluation packet must preserve actual responses and dev identity."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from test_training_data import response, tree_for
from export_dpo_comparison_review import export_comparison_review, main
from telemetry_reasoning.eval.review import fingerprint, read_jsonl, verify_packet
from telemetry_reasoning.models.llm import parse_response
from telemetry_reasoning.models.preference_review import import_preference_decisions
from telemetry_reasoning.models.prompts import build_prompt
from telemetry_reasoning.schemas import Task
from telemetry_reasoning.sim.dataset_certification import inventory_sha256


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture
def comparison_case(tmp_path):
    """Schema/provenance fixture only; never a real GPU or human result."""
    bt = tmp_path / "evaluation"
    manifest_path, cohort_path = tmp_path / "dataset.json", tmp_path / "cohort.json"
    split_rows = {"train": [], "dev": [], "test": []}
    inventory, cohort_rows, groups, trees = {}, [], {}, {}
    for task in Task:
        groups[task.value] = {"train": [], "dev": [], "test": []}
        for split, count in (("train", 4), ("dev", 2)):
            condition = split + "-group"
            groups[task.value][split] = [condition]
            for i in range(count):
                pair = f"fixture-{split}-{i}"
                tree = tree_for(task, pair)
                source = {"task": task.value, "pair_id": pair, "initial_condition_id": condition,
                    "failure_mode": tree.metadata.failure_mode.value,
                    "success_file": f"{task.value}/{tree.metadata.success_file}",
                    "failure_file": f"{task.value}/{tree.metadata.failure_file}"}
                split_rows[split].append(source)
                for field in ("success_file", "failure_file"):
                    inventory[source[field]] = {"sha256": "0" * 64, "size_bytes": 0}
                prompt = build_prompt(tree, "main", serialization="telemetry_columnar_v1")
                cohort_rows.append({"task": task.value, "pair_id": pair, "split": split,
                    "initial_condition_id": condition, "input_tokens": 100, "prompt_sha256": prompt.prompt_sha256})
                if split == "dev":
                    write_json(bt / task.value / "bt" / f"pair_{pair}_bt.json", tree.model_dump(mode="json"))
                    trees[task.value, pair] = tree
    dataset = {"manifest_version": 2, "hash_algorithm": "sha256", "files": inventory,
               "source_inventory_sha256": inventory_sha256(inventory),
               "splits": {"split_unit": "initial_condition_id", "splits": split_rows,
                          "condition_assignments": groups}}
    write_json(manifest_path, dataset)
    cohort = {"schema_version": 1, "kind": "prospective_preference_cohort",
              "scope": "fitting_pairs_within_existing_train_dev_groups", "synthetic": False,
              "test_data_used": False, "dataset_manifest_sha256": fingerprint(manifest_path)["sha256"],
              "pairs": cohort_rows, "counts": {"train": 8, "dev": 4},
              "context_tokens": 49152, "reserved_output_tokens": 2048}
    write_json(cohort_path, cohort)
    roots = {arm: tmp_path / arm for arm in ("control", "after")}
    for arm, root in roots.items():
        for task in Task:
            predictions, requests, completions = [], [], []
            for (t, pair), tree in trees.items():
                if t != task.value:
                    continue
                prompt = build_prompt(tree, "main", serialization="telemetry_columnar_v1")
                text = response("Fixture anonymous candidate A uncertainty." if arm == "control" else
                                "Fixture anonymous candidate B uncertainty.")
                prediction = parse_response(text, prompt, pair, "hf")
                request = {"pair_id": pair, "model_variant": "main", "prompt_sha256": prompt.prompt_sha256,
                           "completion_sha256": hashlib.sha256(text.encode()).hexdigest(), "status": "abstain",
                           "finish_reason": "eos", "output_tokens": 20}
                predictions.append(prediction)
                requests.append(request)
                completions.append({**request, "backend": "hf", "text": text, "messages": prompt.messages})
            write_rows(root / task.value / "main.jsonl", predictions)
            write_rows(root / task.value / "completions.jsonl", completions)
            write_json(root / task.value / "run_manifest.json", {
                "backend": "hf", "synthetic": False, "variants": ["main"], "requests": requests})
    result = {"before_dir": roots["control"], "after_dir": roots["after"], "bt_dir": bt,
              "manifest": manifest_path, "cohort": cohort_path,
              "comparison_dir": tmp_path / "comparison", "output_dir": tmp_path / "human-evaluation"}
    def bind_report():
        files = [manifest_path, cohort_path, *sorted(bt.rglob("*.json"))]
        for root in roots.values():
            files.extend(sorted(root.rglob("*.json")))
            files.extend(sorted(root.rglob("*.jsonl")))
        write_json(result["comparison_dir"] / "comparison.json", {
            "comparison_valid": True, "kind": "paired_small_dpo_pilot", "split": "dev",
            "test_data_used": False, "n_pairs": 4, "sources": [fingerprint(path) for path in files],
            "tasks": {task.value: {name: {"manifest": fingerprint(root / task.value / "run_manifest.json")}
                                     for name, root in (("before", roots["control"]), ("after", roots["after"]))}
                      for task in Task}})
    bind_report()
    return result, bind_report


def mutate_case(case, *, unchanged=(), errors=()):
    """Retain realistic request/raw accounting for no-change and model failures."""
    keys = [(task.value, f"fixture-dev-{i}") for task in Task for i in range(2)]
    for task in Task:
        directory = case["after_dir"] / task.value
        original = case["before_dir"] / task.value
        predictions = read_jsonl(directory / "main.jsonl")
        completions = read_jsonl(directory / "completions.jsonl")
        run = json.loads((directory / "run_manifest.json").read_text())
        old_predictions = read_jsonl(original / "main.jsonl")
        old_completions = read_jsonl(original / "completions.jsonl")
        old_run = json.loads((original / "run_manifest.json").read_text())
        for i, prediction in enumerate(predictions):
            number = keys.index((task.value, prediction["pair_id"]))
            if number in unchanged:
                predictions[i] = old_predictions[i]
                completions[i] = old_completions[i]
                run["requests"][i] = old_run["requests"][i]
            if number in errors:
                predictions[i] = {**prediction, "status": "error", "explanation": "Fixture execution failure."}
                run["requests"][i].update(status="error", error_type="FixtureExecutionFailure")
                run["requests"][i].pop("completion_sha256", None)
        completions = [completion for completion in completions
                       if keys.index((task.value, completion["pair_id"])) not in errors]
        write_rows(directory / "main.jsonl", predictions)
        write_rows(directory / "completions.jsonl", completions)
        write_json(directory / "run_manifest.json", run)


def test_blinded_actual_responses_labels_and_visible_zip_are_dev_only(comparison_case, tmp_path):
    case, _ = comparison_case
    receipt = export_comparison_review(**case)
    output = case["output_dir"]
    assert receipt["counts"] == {"changed_usable": 4, "unchanged": 0, "unreviewable": 0}
    assert receipt["evaluation_only"] is True and receipt["training_eligible"] is False
    packet = verify_packet(output / "packet", "preference_review")
    assert packet["rows"] == {"train": 0, "dev": 4}
    assert packet["scope"].startswith("evaluation_only")
    items = read_jsonl(output / "packet/blinded.jsonl")
    assert all(item["reference_failure_mode"] == "position_error" for item in items)
    for item in items:
        assert len(item["candidates"]) == 2
        assert all(set(candidate["response"]) == {"predicted_failure_mode", "predicted_subtask", "explanation", "evidence", "status"}
                   for candidate in item["candidates"])
        assert {candidate["response"]["explanation"] for candidate in item["candidates"]} == {
            "Fixture anonymous candidate A uncertainty.", "Fixture anonymous candidate B uncertainty."}
        assert "reference_failure_mode" not in json.dumps(item["messages"])
        assert not {"pair_id", "split", "source", "before", "after"} & set(item)
    private = read_jsonl(output / "packet/private_key.jsonl")
    assert all(item["split"] == "dev" for item in private)
    assert {p["candidates"]["C1"]["run"]["path"].split("/")[-3] for p in private} == {"control", "after"}
    with zipfile.ZipFile(output / "reviewer-packet.zip") as archive:
        assert set(archive.namelist()) == {"workbook.html", "workbook.md", "blinded.jsonl",
                                          "decisions_template.jsonl", "REVIEW_INSTRUCTIONS.txt"}
        for name in archive.namelist():
            raw = archive.read(name).decode()
            assert "private_key" not in raw and str(case["before_dir"]) not in raw
            assert "fixture-dev-" not in raw and "fixture-train-" not in raw
    # Even fully supplied preferences from this evaluation packet cannot qualify
    # a train/dev optimizer export. These are fixture assertions, not reviews.
    decisions = read_jsonl(output / "packet/decisions_template.jsonl")
    for row in decisions:
        row.update(annotation_id="fixture-" + row["item_id"], reviewer_id="fixture-only",
                   reviewed_at="2026-11-23T12:00:00-05:00", decision="prefer",
                   chosen_candidate_id="C1", rejected_candidate_id="C2", rationale="Fixture assertion only.")
    path = tmp_path / "fixture-decisions.jsonl"
    write_rows(path, decisions)
    imported = import_preference_decisions(output / "packet", [path], tmp_path / "imported")
    assert imported["training_acceptance"] == "incomplete_review_not_qualified"
    assert imported["rows_by_variant"] == {"main": {"train": 0, "dev": 4}}
    assert not (tmp_path / "imported/reviewed.jsonl").exists()


def test_identical_and_failed_cases_stay_in_full_coverage_without_fake_alternatives(comparison_case):
    case, bind = comparison_case
    mutate_case(case, unchanged=(0, 2), errors=(3,))
    bind()
    receipt = export_comparison_review(**case)
    assert receipt["automatic_evaluation_denominator"] == receipt["expected_dev_cases"] == 4
    assert receipt["counts"] == {"changed_usable": 1, "unchanged": 2, "unreviewable": 1}
    packet = verify_packet(case["output_dir"] / "packet", "preference_review")
    assert packet["n_items"] == 1
    assert packet["rows"] == {"train": 0, "dev": 1}
    subset = json.loads((case["output_dir"] / "dev-review-cohort.json").read_text())
    assert subset["counts"] == {"train": 0, "dev": 1}
    assert all(row["split"] == "dev" for row in subset["pairs"])


@pytest.mark.parametrize("errors", [(), (0, 1, 2, 3)])
def test_no_distinct_usable_cases_produce_receipt_without_packet(comparison_case, errors):
    case, bind = comparison_case
    mutate_case(case, unchanged=() if errors else (0, 1, 2, 3), errors=errors)
    bind()
    receipt = export_comparison_review(**case)
    assert receipt["status"] == "no_changed_usable_responses"
    assert len(receipt["coverage"]) == 4 and receipt["counts"]["changed_usable"] == 0
    assert not (case["output_dir"] / "packet").exists()
    assert not (case["output_dir"] / "reviewer-packet.zip").exists()


def test_parseable_non_eos_completion_is_unreviewable(comparison_case):
    case, bind = comparison_case
    directory = case["after_dir"] / Task.PICK_UP_OBJECT.value
    rows = read_jsonl(directory / "completions.jsonl")
    rows[0]["finish_reason"] = "length"
    write_rows(directory / "completions.jsonl", rows)
    manifest = json.loads((directory / "run_manifest.json").read_text())
    manifest["requests"][0]["finish_reason"] = "length"
    write_json(directory / "run_manifest.json", manifest)
    bind()
    receipt = export_comparison_review(**case)
    assert receipt["counts"] == {"changed_usable": 3, "unchanged": 0, "unreviewable": 1}


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "raw", "prompt", "prediction", "synthetic", "drift", "stale_report", "foreign_cohort"])
def test_unbound_or_confounded_sources_refuse_export(comparison_case, mutation):
    case, bind = comparison_case
    task = Task.PICK_UP_OBJECT.value
    directory = case["after_dir"] / task
    if mutation in {"missing", "duplicate", "prediction"}:
        path = directory / "main.jsonl"
        rows = read_jsonl(path)
        if mutation == "missing":
            rows.pop()
        elif mutation == "duplicate":
            rows.append(deepcopy(rows[0]))
        else:
            rows[0]["explanation"] += " Changed without actual generation."
        write_rows(path, rows)
    elif mutation in {"raw", "prompt"}:
        path = directory / "completions.jsonl"
        rows = read_jsonl(path)
        if mutation == "raw":
            rows[0]["text"] += " "
        else:
            rows[0]["messages"][1]["content"] += " "
        write_rows(path, rows)
    elif mutation in {"synthetic", "stale_report"}:
        path = directory / "run_manifest.json"
        run = json.loads(path.read_text())
        run["synthetic"] = True if mutation == "synthetic" else False
        run["fixture_change"] = True
        write_json(path, run)
    elif mutation == "foreign_cohort":
        cohort = json.loads(case["cohort"].read_text())
        cohort["pairs"][0]["split"] = "dev"
        write_json(case["cohort"], cohort)
    if mutation != "stale_report":
        bind()
    if mutation == "drift":
        path = case["comparison_dir"] / "comparison.json"
        report = json.loads(path.read_text())
        report["comparison_valid"] = False
        write_json(path, report)
    with pytest.raises(ValueError):
        export_comparison_review(**case)
    assert not case["output_dir"].exists()


def test_cli_reports_no_changes_and_refuses_output_reuse(comparison_case, capsys):
    case, bind = comparison_case
    mutate_case(case, unchanged=(0, 1, 2, 3))
    bind()
    args = [part for key, value in case.items() for part in ("--" + key.replace("_", "-"), str(value))]
    assert main(args) == 0
    assert "no_changed_usable_responses" in capsys.readouterr().out
    assert main(args) == 2
    assert "absent" in capsys.readouterr().err


def test_reversed_arms_and_extra_bt_are_refused(comparison_case):
    case, _ = comparison_case
    reverse = {**case, "before_dir": case["after_dir"], "after_dir": case["before_dir"]}
    with pytest.raises(ValueError, match="roles"):
        export_comparison_review(**reverse)
    extra = case["bt_dir"] / Task.PICK_UP_OBJECT.value / "bt/pair_foreign_bt.json"
    extra.write_text("{}")
    with pytest.raises(ValueError, match="exactly"):
        export_comparison_review(**case)
