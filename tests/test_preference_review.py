"""Prospective preferences require immutable inputs and supplied human decisions."""

from __future__ import annotations

import copy
import hashlib
import json

import pytest

from test_training_data import case as training_case, response
from telemetry_reasoning.eval.review import read_jsonl
from telemetry_reasoning.models.preference_review import export_preference_packet, import_preference_decisions
from telemetry_reasoning.models.training_data import prepare_training_data
from telemetry_reasoning.models.prompts import build_prompt


@pytest.fixture
def prospective(training_case, tmp_path):
    data = training_case
    grouping = data["manifest"]["splits"]
    pair = grouping["splits"]["train"].pop()
    grouping["splits"]["dev"].append(pair)
    grouping["condition_assignments"][pair["task"]] = {"train": [], "dev": ["7"], "test": []}
    data["write"]()
    candidates = []
    for split in ("train", "dev"):
        for source in grouping["splits"][split]:
            candidates.append({"task": source["task"], "pair_id": source["pair_id"], "model_variant": "main",
                "candidates": [{"response": response(text),
                    "source": {"kind": "proposed", "proposal_id": f"{source['task']}-{i}",
                               "rationale": "Test proposal on actual supplied fixture observations; no review claim."}}
                    for i, text in enumerate(("The observations do not identify a cause.", "The cause is uncertain from these retained samples."))]})
    path = tmp_path / "candidates.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in candidates))
    data.update(candidates=candidates, candidates_path=path, packet=tmp_path / "review-packet")
    return data


def export(data, **kwargs):
    return export_preference_packet(data["root"], data["candidates_path"], data["manifest_path"], data["packet"],
                                    scope="Bounded engineering fixture, not a scientific study.", **kwargs)


def decisions(data, tmp_path, *, filename="decisions.jsonl"):
    rows = read_jsonl(data["packet"] / "decisions_template.jsonl")
    for row in rows:
        row.update(annotation_id="annotation-" + row["item_id"], reviewer_id="actual-test-reviewer",
            reviewed_at="2026-11-19T12:00:00-05:00", decision="prefer", chosen_candidate_id="C1",
            rejected_candidate_id="C2", rationale="A fixture assertion only; tests make no real human review claim.")
    path = tmp_path / filename
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return rows, path


def test_packets_blind_identities_and_only_actual_import_supplies_preferences(prospective, tmp_path):
    receipt = export(prospective)
    assert receipt["review_status"] == "awaiting_human_decisions" and receipt["rows"] == {"train": 1, "dev": 1}
    rows = read_jsonl(prospective["packet"] / "blinded.jsonl")
    for row in rows:
        text = json.dumps(row)
        assert "same-local-id" not in text and "perturbation" not in text
        assert "model_variant" not in row and "split" not in row and "source" not in text
    _, path = decisions(prospective, tmp_path)
    result = import_preference_decisions(prospective["packet"], [path], tmp_path / "imported")
    assert result["training_acceptance"] == "reviewed_annotations_supplied"
    formatted = prepare_training_data(prospective["root"], tmp_path / "imported/reviewed.jsonl",
        prospective["manifest_path"], tmp_path / "formatted")
    assert formatted["rows"] == {"train": 1, "dev": 1}
    assert formatted["effective_configuration"]["prompt_serialization"] == "legacy_json_v1"
    sidecar = read_jsonl(tmp_path / "formatted/records.jsonl")
    assert all(row["preference_provenance"]["packet_id"] == receipt["packet_id"] for row in sidecar)


def test_blank_form_not_reviewed_and_missing_disputed_remain_explicit(prospective, tmp_path):
    export(prospective, min_raters=2)
    with pytest.raises(ValueError, match="nonempty|decision"):
        import_preference_decisions(prospective["packet"], [prospective["packet"] / "decisions_template.jsonl"], tmp_path / "bad")
    rows, path = decisions(prospective, tmp_path)
    result = import_preference_decisions(prospective["packet"], [path], tmp_path / "missing")
    assert len(result["missing_items"]) == 2 and result["training_acceptance"] == "incomplete_review_not_qualified"
    assert not (tmp_path / "missing/reviewed.jsonl").exists()
    for row in copy.deepcopy(rows):
        row.update(annotation_id=row["annotation_id"] + "-second", reviewer_id="second-reviewer",
                   chosen_candidate_id="C2", rejected_candidate_id="C1")
        rows.append(row)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = import_preference_decisions(prospective["packet"], [path], tmp_path / "disputed")
    assert len(result["disputed_items"]) == 2 and not (tmp_path / "disputed/reviewed.jsonl").exists()


@pytest.mark.parametrize("mutation,match", [
    (lambda row: row.update(reviewed_at="2026-11-19T12:00:00"), "timezone"),
    (lambda row: row.update(prompt_sha256="f" * 64), "stale"),
    (lambda row: row.update(chosen_candidate_id="C2"), "differ semantically"),
    (lambda row: row.update(chosen_candidate_id="unknown"), "unknown candidate"),
    (lambda row: row.update(decision="synthetic_demo"), "decision"),
    (lambda row: row.update(reviewer_id=" "), "nonempty"),
])
def test_invalid_actual_decisions_refused(prospective, tmp_path, mutation, match):
    export(prospective)
    rows, path = decisions(prospective, tmp_path)
    mutation(rows[0])
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match=match):
        import_preference_decisions(prospective["packet"], [path], tmp_path / "invalid")


def test_changed_bt_or_manifest_cannot_be_rebound_to_old_review(prospective, tmp_path):
    export(prospective)
    _, path = decisions(prospective, tmp_path)
    bt_path = next(prospective["root"].rglob("*.json"))
    bt_path.write_text(bt_path.read_text() + "\n")
    with pytest.raises(ValueError, match="source changed"):
        import_preference_decisions(prospective["packet"], [path], tmp_path / "stale")


def test_test_cohort_and_incomplete_groups_refused(prospective):
    grouping = prospective["manifest"]["splits"]
    pair = grouping["splits"]["dev"].pop()
    grouping["splits"]["test"].append(pair)
    grouping["condition_assignments"][pair["task"]] = {"train": [], "dev": [], "test": ["7"]}
    prospective["write"]()
    with pytest.raises(ValueError, match="held-out test"):
        export(prospective)


def test_synthetic_candidate_provenance_prohibited(prospective):
    prospective["candidates"][0]["candidates"][0]["source"]["kind"] = "synthetic_demo"
    prospective["candidates_path"].write_text("".join(json.dumps(row) + "\n" for row in prospective["candidates"]))
    with pytest.raises(ValueError, match="synthetic"):
        export(prospective)


def test_corrected_responses_require_observed_evidence(prospective, tmp_path):
    export(prospective)
    rows, path = decisions(prospective, tmp_path)
    item = read_jsonl(prospective["packet"] / "blinded.jsonl")[0]
    stage = "approach" if item["task"] == "pick_up_object" else "maintain_grasp"
    rows[0].update(chosen_candidate_id=None, chosen_response=json.loads(response(
        "Unsupported invented observation", mode="position_error", subtask=stage,
        evidence=[{"subtask": stage, "timestamp": 0.0, "feature": "contact_force", "value": 1000.0}])))
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="evidence must match"):
        import_preference_decisions(prospective["packet"], [path], tmp_path / "unsupported")


def test_compact_packets_and_training_use_exact_same_prompt(prospective, tmp_path):
    export(prospective, prompt_serialization="telemetry_columnar_v1")
    _, path = decisions(prospective, tmp_path)
    import_preference_decisions(prospective["packet"], [path], tmp_path / "imported")
    result = prepare_training_data(prospective["root"], tmp_path / "imported/reviewed.jsonl",
        prospective["manifest_path"], tmp_path / "formatted", prompt_serialization="telemetry_columnar_v1")
    assert result["effective_configuration"]["prompt_serialization"] == "telemetry_columnar_v1"
    with pytest.raises(ValueError, match="hashes"):
        prepare_training_data(prospective["root"], tmp_path / "imported/reviewed.jsonl",
            prospective["manifest_path"], tmp_path / "wrong-serialization")


def test_model_candidates_bind_exact_run_prompt_and_reject_stub_sources(prospective, tmp_path):
    from telemetry_reasoning.models.prompts import build_prompt
    spec = prospective["candidates"][0]
    candidate = spec["candidates"][0]
    prompt = build_prompt(prospective["trees"][spec["task"]], "main")
    prediction = tmp_path / "source_prediction.jsonl"
    prediction.write_text(json.dumps({**json.loads(candidate["response"]), "pair_id": spec["pair_id"],
                                     "model_variant": "main", "backend": "hf"}) + "\n")
    run = tmp_path / "source_run.json"
    manifest = {"backend": "hf", "synthetic": False,
                "requests": [{"pair_id": spec["pair_id"], "model_variant": "main", "prompt_sha256": "f" * 64}]}
    run.write_text(json.dumps(manifest))
    candidate["source"] = {"kind": "model_output", "prediction_file": str(prediction), "run_file": str(run)}
    prospective["candidates_path"].write_text("".join(json.dumps(row) + "\n" for row in prospective["candidates"]))
    with pytest.raises(ValueError, match="exact current prompt"):
        export(prospective)
    manifest["requests"][0]["prompt_sha256"] = prompt.prompt_sha256
    manifest.update(backend="stub", synthetic=True)
    run.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="never synthetic"):
        export(prospective)
    manifest.update(backend="hf", synthetic=False)
    run.write_text(json.dumps(manifest))
    export(prospective)
    private = read_jsonl(prospective["packet"] / "private_key.jsonl")
    assert any(source.get("kind") == "model_output" and source.get("completion_sha256")
               for row in private for source in row["candidates"].values())


def test_manifest_group_selection_cannot_drop_a_pair(prospective):
    manifest = prospective["manifest"]
    source = dict(manifest["splits"]["splits"]["train"][0])
    source["pair_id"] = "another-member-of-this-condition"
    source.update(success_file=f"{source['task']}/success/another.csv",
                  failure_file=f"{source['task']}/failure/another.csv")
    manifest["splits"]["splits"]["train"].append(source)
    for field in ("success_file", "failure_file"):
        manifest["files"][source[field]] = {"sha256": "0" * 64, "size_bytes": 0}
    from telemetry_reasoning.sim.dataset_certification import inventory_sha256
    manifest["source_inventory_sha256"] = inventory_sha256(manifest["files"])
    prospective["write"]()
    with pytest.raises(ValueError, match="groups must be intact"):
        export(prospective)


@pytest.fixture
def fitting_cohort(prospective, tmp_path):
    data = prospective
    manifest = data["manifest"]
    extra = dict(manifest["splits"]["splits"]["train"][0])
    extra.update(pair_id="excluded-over-budget", success_file=f"{extra['task']}/success/extra.csv",
                 failure_file=f"{extra['task']}/failure/extra.csv")
    manifest["splits"]["splits"]["train"].append(extra)
    for name in ("success_file", "failure_file"):
        manifest["files"][extra[name]] = {"sha256": "0" * 64, "size_bytes": 0}
    from telemetry_reasoning.sim.dataset_certification import inventory_sha256
    manifest["source_inventory_sha256"] = inventory_sha256(manifest["files"])
    data["write"]()
    rows = []
    for split in ("train", "dev"):
        for source in manifest["splits"]["splits"][split]:
            if source["pair_id"] == extra["pair_id"]:
                continue
            prompt = build_prompt(data["trees"][source["task"]], "main", serialization="telemetry_columnar_v1")
            rows.append({"task": source["task"], "pair_id": source["pair_id"], "split": split,
                         "initial_condition_id": source["initial_condition_id"], "input_tokens": 100,
                         "prompt_sha256": prompt.prompt_sha256})
    record = {"schema_version": 1, "kind": "prospective_preference_cohort",
              "scope": "fitting_pairs_within_existing_train_dev_groups", "synthetic": False,
              "test_data_used": False, "context_tokens": 65536, "reserved_output_tokens": 2048,
              "dataset_manifest_sha256": hashlib.sha256(data["manifest_path"].read_bytes()).hexdigest(),
              "counts": {"train": 1, "dev": 1}, "pairs": rows}
    path = tmp_path / "fitting-cohort.json"
    path.write_text(json.dumps(record))
    return data, record, path


def test_explicit_fitting_cohort_reports_incomplete_group_without_changing_splits(fitting_cohort, tmp_path):
    data, _, path = fitting_cohort
    receipt = export(data, cohort=path, prompt_serialization="telemetry_columnar_v1")
    incomplete, = [row for row in receipt["group_coverage"] if not row["complete"]]
    assert incomplete["selected_pairs"] == 1 and incomplete["total_pairs"] == 2
    assert incomplete["excluded_pair_ids"] == ["excluded-over-budget"]
    assert receipt["rows"] == {"train": 1, "dev": 1}
    assert receipt["fitting_cohort"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    _, ratings = decisions(data, tmp_path)
    imported = import_preference_decisions(data["packet"], [ratings], tmp_path / "imported")
    assert imported["training_acceptance"] == "reviewed_annotations_supplied"
    formatted = prepare_training_data(data["root"], tmp_path / "imported/reviewed.jsonl",
        data["manifest_path"], data["output"], prompt_serialization="telemetry_columnar_v1")
    assert formatted["rows"] == {"train": 1, "dev": 1}


@pytest.mark.parametrize("change", [
    lambda c: c.update(dataset_manifest_sha256="0" * 64),
    lambda c: c.update(synthetic=True),
    lambda c: c.update(test_data_used=True),
    lambda c: c.update(counts={"train": 2, "dev": 1}),
    lambda c: c["pairs"].pop(),
    lambda c: c["pairs"].append(dict(c["pairs"][0])),
    lambda c: c["pairs"][0].update(split="test"),
    lambda c: c["pairs"][0].update(split="dev"),
    lambda c: c["pairs"][0].update(initial_condition_id="other"),
    lambda c: c["pairs"][0].update(input_tokens=65536),
    lambda c: c["pairs"][0].update(prompt_sha256="0" * 64),
])
def test_fitting_cohort_cannot_hide_a_missing_pair_or_change_sources(fitting_cohort, change):
    data, cohort, path = fitting_cohort
    change(cohort)
    path.write_text(json.dumps(cohort))
    with pytest.raises(ValueError):
        export(data, cohort=path, prompt_serialization="telemetry_columnar_v1")
    assert not data["packet"].exists()


def test_fitting_cohort_hash_is_still_required_when_decisions_are_imported(fitting_cohort, tmp_path):
    data, cohort, path = fitting_cohort
    export(data, cohort=path, prompt_serialization="telemetry_columnar_v1")
    _, ratings = decisions(data, tmp_path)
    cohort["counts"]["train"] = 2
    path.write_text(json.dumps(cohort))
    with pytest.raises(ValueError, match="changed"):
        import_preference_decisions(data["packet"], [ratings], tmp_path / "imported")
