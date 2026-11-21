"""Capacity audits prove exact sequences but never invent preference labels."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

import pytest

from test_preference_review import fitting_cohort, prospective, training_case, export  # noqa: F401
from telemetry_reasoning.eval.review import fingerprint, read_jsonl
from telemetry_reasoning.models.prompts import build_prompt


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("preference_capacity_audit_tests", ROOT / "scripts/audit_preference_capacity.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class Tokenizer:
    eos_token_id = 2
    chat_template = "character tokenizer fixture"
    omit_eos = False
    merge_boundary = False
    duplicate_eos = False

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize
        text = "SYSTEM:" + messages[0]["content"] + " USER:" + messages[1]["content"] + " ASSISTANT:"
        if add_generation_prompt:
            return text
        return text + messages[-1]["content"] + ("" if self.omit_eos else "<EOS>")

    def __call__(self, text, *, add_special_tokens):
        assert not add_special_tokens
        has_eos = text.endswith("<EOS>")
        raw = text[:-5] if has_eos else text
        ids = [ord(char) + 3 for char in raw]
        if self.merge_boundary and has_eos:
            ids[0] += 1
        return {"input_ids": ids + ([2, 2] if self.duplicate_eos and has_eos else [2] if has_eos else [])}


@pytest.fixture
def capacity_packet(fitting_cohort, monkeypatch, tmp_path):
    data, declared, path = fitting_cohort
    tokenizer = Tokenizer()
    for row in declared["pairs"]:
        prompt = build_prompt(data["trees"][row["task"]], "main", serialization="telemetry_columnar_v1")
        rendered = tokenizer.apply_chat_template(prompt.messages, tokenize=False, add_generation_prompt=True)
        row["input_tokens"] = len(tokenizer(rendered, add_special_tokens=False)["input_ids"])
    path.write_text(json.dumps(declared))
    export(data, cohort=path, prompt_serialization="telemetry_columnar_v1")
    directory = tmp_path / "tokenizer"
    directory.mkdir()
    (directory / "tokenizer.json").write_text("{}")
    lock = {"model_id": "fixture", "revision": "fixture", "files": {
        "tokenizer.json": {name: fingerprint(directory / "tokenizer.json")[name] for name in ("sha256", "size_bytes")}}}
    monkeypatch.setattr(audit, "load_cpu_tokenizer", lambda supplied: (tokenizer, lock))
    return data, declared, path, tokenizer, directory


def run(data, tmp_path):
    fixture, _, path, _, tokenizer = data
    return audit.audit_preference_capacity(fixture["packet"], path, tokenizer, tmp_path / "audited")


def test_capacity_audit_proves_prompt_prefix_masks_eos_and_unordered_candidate_slots(capacity_packet, tmp_path):
    report = run(capacity_packet, tmp_path)
    assert report["counts"] == {"train": 1, "dev": 1}
    assert report["qualified_for_project_training"] is False and report["human_preferences_created"] == 0
    assert report["weights_loaded"] is False and report["device_initialized"] is False
    assert report["all_candidate_completions_covered_by_pilot_tail"] is True
    for item in report["items"]:
        assert [row["candidate_id"] for row in item["candidates"]] == ["C1", "C2"]
        for row in item["candidates"]:
            assert row["exact_prompt_token_prefix"] is True and row["rendered_eos_count"] == 1
            assert row["total_tokens"] == item["prompt_tokens"] + row["completion_tokens_including_eos"]
            assert len(row["full_ids_sha256"]) == len(row["completion_loss_mask_sha256"]) == 64
    plan = json.loads((tmp_path / "audited/shape_plan.json").read_text())
    assert plan["probe_lengths"] == [24576, 32768, 49152, 57344]
    assert plan["completion_tokens"] == 512 and plan["real_prompt_or_candidate_token_ids_included"] is False
    assert plan["audit_sha256"] == hashlib.sha256((tmp_path / "audited/candidate_capacity_audit.json").read_bytes()).hexdigest()
    assert "prompt_ids" not in (tmp_path / "audited/candidate_capacity_audit.json").read_text().replace("prompt_ids_sha256", "")


@pytest.mark.parametrize("problem,match", [("merge_boundary", "boundary"), ("omit_eos", "EOS"), ("duplicate_eos", "exactly one")])
def test_altered_assistant_boundary_or_eos_cannot_pass(capacity_packet, tmp_path, problem, match):
    setattr(capacity_packet[3], problem, True)
    with pytest.raises(ValueError, match=match):
        run(capacity_packet, tmp_path)
    assert not (tmp_path / "audited").exists()


def test_changed_cohort_bytes_refused_even_when_semantics_unchanged(capacity_packet, tmp_path):
    path = capacity_packet[2]
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="source changed|exact prospective"):
        run(capacity_packet, tmp_path)


def _rewrite_packet_metadata(data, declared, path):
    path.write_text(json.dumps(declared))
    manifest_path = data["packet"] / "packet_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    new = fingerprint(path)
    manifest["fitting_cohort"] = new
    manifest["sources"] = [new if row["path"] == str(path.resolve()) else row for row in manifest["sources"]]
    manifest_path.write_text(json.dumps(manifest))


def test_remeasured_prompt_count_must_match_original_cohort_audit(capacity_packet, tmp_path):
    data, declared, path, _, _ = capacity_packet
    declared["pairs"][0]["input_tokens"] += 1
    _rewrite_packet_metadata(data, declared, path)
    with pytest.raises(ValueError, match="prompt count differs"):
        run(capacity_packet, tmp_path)


def test_prompt_plus_output_reserve_must_fit_context_without_truncation(capacity_packet, tmp_path):
    data, declared, path, _, _ = capacity_packet
    declared["context_tokens"] = max(row["input_tokens"] for row in declared["pairs"]) + 1
    _rewrite_packet_metadata(data, declared, path)
    with pytest.raises(ValueError, match="above|exceeds context"):
        run(capacity_packet, tmp_path)


def test_unverified_packet_artifact_changes_refused(capacity_packet, tmp_path):
    path = capacity_packet[0]["packet"] / "blinded.jsonl"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="artifact changed"):
        run(capacity_packet, tmp_path)


def test_output_is_fresh_and_no_blank_review_becomes_training_data(capacity_packet, tmp_path):
    data = capacity_packet[0]
    run(capacity_packet, tmp_path)
    assert all(not row["decision"] for row in read_jsonl(data["packet"] / "decisions_template.jsonl"))
    assert not (tmp_path / "audited/train.jsonl").exists()
    with pytest.raises(ValueError, match="output must be absent"):
        run(capacity_packet, tmp_path)


def test_cited_abstention_is_rejected_by_unchanged_protocol_with_item_context(capacity_packet, tmp_path):
    data, _, cohort, _, _ = capacity_packet
    spec = data["candidates"][0]
    node = data["trees"][spec["task"]].subtasks[0]
    sample = node.failure_samples[0]
    candidate = spec["candidates"][0]
    response = json.loads(candidate["response"])
    response["evidence"] = [{"subtask": node.subtask.value, "timestamp": sample.timestamp,
                             "feature": "obj_pos", "value": sample.obj_pos}]
    candidate["response"] = json.dumps(response)
    data["candidates_path"].write_text("".join(json.dumps(row) + "\n" for row in data["candidates"]))
    shutil.rmtree(data["packet"])
    export(data, cohort=cohort, prompt_serialization="telemetry_columnar_v1")
    item, invalid = next((item, candidate) for item in read_jsonl(data["packet"] / "blinded.jsonl")
                         for candidate in item["candidates"] if candidate["response"]["evidence"])
    with pytest.raises(ValueError, match=f"{item['item_id']}/{invalid['candidate_id']}: invalid observed JSON bytes") as error:
        run(capacity_packet, tmp_path)
    assert error.value.__cause__ is not None
    assert not (tmp_path / "audited").exists()
