"""Candidate proposals bind real-source contracts; fixtures make no HF claim."""

from __future__ import annotations

import copy
import hashlib
import json

import pytest

from test_training_data import case as training_case, response, tree_for
from telemetry_reasoning.eval.review import canonical, fingerprint, read_jsonl, verify_packet
from telemetry_reasoning.models.llm import parse_response
from telemetry_reasoning.models.constrained_bytes import validate_completion_text
from telemetry_reasoning.models.preference_review import export_preference_packet
from telemetry_reasoning.models.prompts import build_prompt
from telemetry_reasoning.models.review_candidates import prepare_candidates, uncertainty_proposal, _grounded_uncertainty_proposal
from telemetry_reasoning.schemas import Task


@pytest.fixture
def candidate_sources(training_case, tmp_path):
    data = training_case
    grouping = data["manifest"]["splits"]
    pair = grouping["splits"]["train"].pop()
    grouping["splits"]["dev"].append(pair)
    grouping["condition_assignments"][pair["task"]] = {"train": [], "dev": ["7"], "test": []}
    data["write"]()
    records, pairs = [], []
    for split in ("train", "dev"):
        for row in grouping["splits"][split]:
            task, pair_id = row["task"], row["pair_id"]
            prompt = build_prompt(data["trees"][task], "main", serialization="telemetry_columnar_v1")
            raw = response("Fixture abstention: this test makes no actual model or review claim.")
            sha = hashlib.sha256(raw.encode()).hexdigest()
            prediction = parse_response(raw, prompt, pair_id, "hf")
            directory = tmp_path / "sources" / task
            directory.mkdir(parents=True)
            (directory / "main.jsonl").write_text(json.dumps(prediction) + "\n")
            request = {"pair_id": pair_id, "model_variant": "main", "prompt_sha256": prompt.prompt_sha256,
                       "completion_sha256": sha, "status": "abstain"}
            (directory / "run_manifest.json").write_text(json.dumps({
                "backend": "hf", "synthetic": False, "requests": [request]}))
            (directory / "completions.jsonl").write_text(json.dumps({**request,
                "backend": "hf", "text": raw, "messages": prompt.messages}) + "\n")
            records.append({**request, "task": task, "split": split, "initial_condition_id": "7",
                "prediction_file": str(directory / "main.jsonl"), "run_file": str(directory / "run_manifest.json")})
            pairs.append({"task": task, "pair_id": pair_id, "split": split, "initial_condition_id": "7",
                          "prompt_sha256": prompt.prompt_sha256, "input_tokens": 100})
    cohort = {"schema_version": 1, "kind": "prospective_preference_cohort",
        "scope": "fitting_pairs_within_existing_train_dev_groups",
        "dataset_manifest_sha256": fingerprint(data["manifest_path"])["sha256"],
        "synthetic": False, "test_data_used": False, "pairs": pairs, "counts": {"train": 1, "dev": 1},
        "context_tokens": 65536, "reserved_output_tokens": 2048}
    cohort_path = tmp_path / "cohort.json"
    cohort_path.write_text(json.dumps(cohort))
    index = {"status": "verified_actual_model_candidate_sources", "count": 2,
             "counts_by_split": {"train": 1, "dev": 1}, "records": records,
             "source_cohort": {key: fingerprint(cohort_path)[key] for key in ("sha256", "size_bytes")}}
    index_path = tmp_path / "source-index.json"
    index_path.write_text(json.dumps(index))
    data.update(cohort_path=cohort_path, index_path=index_path, index=index, cohort=cohort,
                candidate_output=tmp_path / "prepared")
    return data


def prepare(data):
    return prepare_candidates(data["index_path"], data["cohort_path"], data["manifest_path"],
                              data["root"], data["candidate_output"])


def test_preparation_exports_blindable_unordered_sources_without_human_choices(candidate_sources, tmp_path):
    data = candidate_sources
    receipt = prepare(data)
    assert receipt["count"] == 2 and receipt["counts_by_split"] == {"train": 1, "dev": 1}
    assert receipt["contrasts"] == {"abstention_evidence_summary": 2}
    assert receipt["human_decisions"] == 0 and receipt["training_eligible"] is False
    assert verify_packet(data["candidate_output"], "preference_candidate_preparation")["count"] == 2
    candidates = read_jsonl(data["candidate_output"] / "candidates.jsonl")
    audits = {(row["task"], row["pair_id"]): row for row in read_jsonl(data["candidate_output"] / "audit.jsonl")}
    for item in candidates:
        assert "chosen" not in item and "rejected" not in item
        assert [candidate["source"]["kind"] for candidate in item["candidates"]] == ["model_output", "proposed"]
        actual, proposed = [json.loads(candidate["response"]) for candidate in item["candidates"]]
        assert actual["status"] == proposed["status"] == "abstain"
        assert proposed["evidence"] == actual["evidence"] == []
        audit = audits[item["task"], item["pair_id"]]
        assert audit["novel_exact_observations"] == len(audit["grounding_records"]) > 0
        assert audit["structured_abstention_evidence_items"] == 0
        assert "novel_exact_citations" not in audit
        prompt = build_prompt(data["trees"][item["task"]], "main", serialization="telemetry_columnar_v1")
        for grounding in audit["grounding_records"]:
            observation, row = grounding["observation"], grounding["source_row"]
            assert row in [row for node in prompt.payload["subtasks"] for row in node["failure_samples"]]
            assert observation["value"] == row[observation["feature"]]
            assert f"{observation['feature']}={canonical(observation['value'])}" in proposed["explanation"]
        assert validate_completion_text(prompt, protocol_wire(proposed), max_new_tokens=65536)["complete"] is True
    packet_dir = tmp_path / "packet"
    manifest = export_preference_packet(data["root"], data["candidate_output"] / "candidates.jsonl",
        data["manifest_path"], packet_dir, scope="Engineering fixture; no actual review claim.",
        prompt_serialization="telemetry_columnar_v1", cohort=data["cohort_path"], min_raters=3)
    assert manifest["review_status"] == "awaiting_human_decisions"
    assert all(not row["decision"] for row in read_jsonl(packet_dir / "decisions_template.jsonl"))
    blinded = (packet_dir / "blinded.jsonl").read_text()
    assert "proposal_id" not in blinded and "prediction_file" not in blinded
    assert "observed_uncertainty_proposal_v2" not in blinded
    assert "grounding_records" not in blinded and "source_row" not in blinded
    # Raw completion bytes are also part of the preparation source inventory.
    raw_path = tmp_path / "sources" / "pick_up_object" / "completions.jsonl"
    raw_path.write_text(raw_path.read_text() + "\n")
    with pytest.raises(ValueError, match="source changed"):
        verify_packet(data["candidate_output"], "preference_candidate_preparation")


def test_proposal_uses_exact_novel_observations_and_is_invariant_to_hidden_labels():
    tree = tree_for(Task.PICK_UP_OBJECT)
    prompt = build_prompt(tree, "main", serialization="telemetry_columnar_v1")
    actual = json.loads(response("Fixture supported mode", mode="position_error", subtask="approach",
        evidence=[{"subtask": "lift", "timestamp": 6.0, "feature": "obj_pos", "value": [0.1, 0.2, 0.25]}]))
    proposed, grounding = _grounded_uncertainty_proposal(prompt, actual)
    assert proposed["predicted_failure_mode"] is None and proposed["predicted_subtask"] is None
    assert proposed["evidence"] == []
    assert grounding and all(item["observation"] not in actual["evidence"] for item in grounding)
    parse_response(canonical(proposed), prompt, "fixture", "stub")
    assert len(canonical(proposed["explanation"]).encode()) - 2 <= 512
    changed = tree.model_copy(deep=True)
    changed.metadata.failure_mode = "orientation_error"
    changed.metadata.perturbation_value = 93471.25
    changed.metadata.seed = 123
    changed_prompt = build_prompt(changed, "main", serialization="telemetry_columnar_v1")
    assert changed_prompt.messages == prompt.messages
    assert uncertainty_proposal(changed_prompt, actual) == proposed


def protocol_wire(response):
    return json.dumps({name: response[name] for name in (
        "predicted_failure_mode", "predicted_subtask", "explanation", "evidence", "status")},
        ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def test_old_cited_abstention_is_parser_valid_but_byte_protocol_incompatible():
    prompt = build_prompt(tree_for(Task.PICK_UP_OBJECT), "main", serialization="telemetry_columnar_v1")
    proposal, grounding = _grounded_uncertainty_proposal(prompt, json.loads(response("Fixture uncertainty")))
    assert validate_completion_text(prompt, protocol_wire(proposal), max_new_tokens=65536)["complete"]
    incompatible = {**proposal, "evidence": [grounding[0]["observation"]]}
    assert parse_response(protocol_wire(incompatible), prompt, "fixture", "stub")["status"] == "abstain"
    with pytest.raises(ValueError):
        validate_completion_text(prompt, protocol_wire(incompatible), max_new_tokens=65536)


def test_proposal_refuses_empty_observations_and_error_source():
    prompt = build_prompt(tree_for(Task.PICK_UP_OBJECT), "main", serialization="telemetry_columnar_v1")
    actual = json.loads(response("Fixture uncertainty"))
    payload = copy.deepcopy(prompt.payload)
    for node in payload["subtasks"]:
        node["failure_samples"] = []
    from dataclasses import replace
    with pytest.raises(ValueError, match="retained failure"):
        uncertainty_proposal(replace(prompt, payload=payload), actual)
    with pytest.raises(ValueError, match="usable"):
        uncertainty_proposal(prompt, {**actual, "status": "error"})


@pytest.mark.parametrize("part", ["raw", "messages", "backend", "prediction", "hash", "status"])
def test_rewritten_or_synthetic_actual_sources_are_refused_before_publish(candidate_sources, part):
    data = candidate_sources
    record = data["index"]["records"][0]
    from pathlib import Path
    run_path = Path(record["run_file"])
    raw_path = run_path.parent / "completions.jsonl"
    if part == "backend":
        run = json.loads(run_path.read_text())
        run["backend"], run["synthetic"] = "stub", True
        run_path.write_text(json.dumps(run))
    elif part == "prediction":
        pred_path = Path(record["prediction_file"])
        pred = json.loads(pred_path.read_text())
        pred["explanation"] = "A changed prediction no longer matches the raw completion."
        pred_path.write_text(json.dumps(pred) + "\n")
    else:
        raw = json.loads(raw_path.read_text())
        if part == "raw":
            raw["text"] += " "
        elif part == "messages":
            raw["messages"][1]["content"] += " "
        elif part == "status":
            raw["status"] = "error"
        else:
            raw["completion_sha256"] = "f" * 64
        raw_path.write_text(json.dumps(raw) + "\n")
    with pytest.raises(ValueError, match="actual HF|provenance disagree"):
        prepare(data)
    assert not data["candidate_output"].exists()


def test_incomplete_sources_and_held_out_cohort_cannot_be_prepared(candidate_sources):
    data = candidate_sources
    data["index"]["records"].pop()
    data["index_path"].write_text(json.dumps(data["index"]))
    with pytest.raises(ValueError, match="every declared fitting pair"):
        prepare(data)
    data["cohort"]["pairs"][0]["split"] = "test"
    data["cohort_path"].write_text(json.dumps(data["cohort"]))
    data["index"]["source_cohort"] = {key: fingerprint(data["cohort_path"])[key] for key in ("sha256", "size_bytes")}
    data["index_path"].write_text(json.dumps(data["index"]))
    with pytest.raises(ValueError, match="unknown/test"):
        prepare(data)
