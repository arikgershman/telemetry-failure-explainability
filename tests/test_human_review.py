"""Source-bound human ratings never arise from a blank exported form."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from telemetry_reasoning.eval.contracts import PredictionFile, PredictionRecord, index_predictions
from telemetry_reasoning.eval.metrics import (
    EvalConfig, RubricConfig, TruthRecord, UncertaintyConfig, evaluate,
)
from telemetry_reasoning.eval.review import (
    SCORES, export_explanation_packet, import_explanation_ratings, read_jsonl,
)


@pytest.fixture
def packet(tmp_path):
    truth = [TruthRecord("p", "pick_up_object", "grasp", "position_error")]
    rec = PredictionRecord(pair_id="p", model_variant="main", predicted_failure_mode=None,
        predicted_subtask=None, explanation="The retained observations do not identify a supported cause.",
        evidence=[], status="abstain", backend="hf")
    indexed = index_predictions(PredictionFile(records=[rec]), ["p"])
    source = tmp_path / "predictions.jsonl"
    source.write_text(rec.model_dump_json() + "\n")
    run = tmp_path / "run.json"
    run.write_text(json.dumps({"backend": "hf", "synthetic": False}))
    view = {"pair_id": "p", "task": "pick_up_object", "overall_goal": "Move object",
            "subtasks": [{"subtask": "grasp", "failure_samples": [{"timestamp": 1.0}]}]}
    root = tmp_path / "packet"
    manifest = export_explanation_packet(truth, indexed, ["main"], root,
        source_files=[source], run_files=[run], views={"p": view}, config=RubricConfig(n_pairs=1))
    return dict(root=root, manifest=manifest, source=source, truth=truth, indexed=indexed, view=view)


def rating(packet, reviewer="human-one", value=4):
    raw = read_jsonl(packet["root"] / "ratings_template.jsonl")[0]
    raw.update(annotation_id="annotation-" + reviewer, reviewer_id=reviewer,
               reviewed_at="2026-11-19T18:12:00-05:00",
               scores={name: value for name in SCORES},
               not_applicable={"causal_support": "No diagnosis is asserted.",
                               "evidence_support": "No citations were supplied."})
    raw["scores"].update(causal_support=None, evidence_support=None)
    return raw


def submit(packet, tmp_path, rows, name="ratings.jsonl"):
    path = tmp_path / name
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return import_explanation_ratings(packet["root"], [path])


def test_abstentions_reviewable_and_metrics_do_not_claim_diagnosis_or_review(packet):
    rows = read_jsonl(packet["root"] / "blinded.jsonl")
    assert len(rows) == 1 and rows[0]["status"] == "abstain"
    assert "pair_id" not in json.dumps(rows)
    assert "model_variant" not in json.dumps(rows) and "backend" not in json.dumps(rows)
    result = evaluate(packet["truth"], packet["indexed"], EvalConfig(), variants=["main", "baseline_1"],
                      views={"p": packet["view"]})
    main = result["variants"]["main"]
    assert main["slices"]["all"]["coverage"] == 0
    assert main["slices"]["all"]["conditional_joint_accuracy"] is None
    assert main["slices"]["all"]["explanation_coverage"] == 1
    assert main["slices"]["all"]["joint_accuracy"] == 0
    assert main["request_coverage"] == 1
    assert not main["explanation_review_complete"]
    assert main["evidence"]["support_rate"] is None
    assert result["variants"]["baseline_1"]["slices"]["all"]["n_missing"] == 1


def test_real_supplied_rating_retains_na_and_provenance(packet, tmp_path):
    report = submit(packet, tmp_path, [rating(packet)])
    assert report["explanation_review_complete"]
    assert report["n_reviewers"] == report["n_ratings"] == 1
    assert report["aggregates"]["causal_support"] == {"n_ratings": 0, "mean": None, "n_not_applicable": 1}
    assert report["ratings"][0]["reviewer_id"] == "human-one"


def test_missing_is_not_complete_and_blank_form_is_rejected(packet, tmp_path):
    report = submit(packet, tmp_path, [])
    assert report["missing_items"] == ["R001"] and not report["explanation_review_complete"]
    assert all(value["mean"] is None for value in report["aggregates"].values())
    with pytest.raises(ValueError, match="nonempty"):
        import_explanation_ratings(packet["root"], [packet["root"] / "ratings_template.jsonl"])


@pytest.mark.parametrize("mutate,match", [
    (lambda r: r["scores"].update(factual_consistency=6), "1..5"),
    (lambda r: r["scores"].update(factual_consistency=True), "1..5"),
    (lambda r: r["scores"].update(factual_consistency="4"), "1..5"),
    (lambda r: r["scores"].update(factual_consistency=None), "completed"),
    (lambda r: r.update(reviewed_at="2026-11-19T12:00:00"), "timezone"),
    (lambda r: r.update(reviewer_id=" "), "nonempty"),
    (lambda r: r.update(item_sha256="f" * 64), "stale"),
    (lambda r: r.update(packet_id="foreign"), "another packet"),
    (lambda r: r["not_applicable"].update(factual_consistency="not convenient"), "not-applicable"),
])
def test_invalid_ratings_rejected(packet, tmp_path, mutate, match):
    raw = rating(packet)
    mutate(raw)
    with pytest.raises(ValueError, match=match):
        submit(packet, tmp_path, [raw])


def test_mutated_source_and_duplicate_annotations_rejected(packet, tmp_path):
    raw = rating(packet)
    with pytest.raises(ValueError, match="duplicate"):
        submit(packet, tmp_path, [raw, raw])
    packet["source"].write_text("changed")
    with pytest.raises(ValueError, match="source changed"):
        submit(packet, tmp_path, [raw])


def test_disagreement_is_measured_and_adjudication_retained(packet, tmp_path):
    values = [rating(packet, value=1), rating(packet, "human-two", value=5)]
    report = submit(packet, tmp_path, values)
    assert report["n_reviewers"] == 2 and report["disputed_items"] == ["R001"]
    assert not report["explanation_review_complete"]
    adjudication = rating(packet, "human-three", value=3)
    adjudication.update(notes="I reviewed the conflicting readings against the observations.",
                        annotation_ids=[row["annotation_id"] for row in values])
    path = tmp_path / "adjudications.jsonl"
    path.write_text(json.dumps(adjudication) + "\n")
    report = import_explanation_ratings(packet["root"], [tmp_path / "ratings.jsonl"], adjudications_path=path)
    assert report["explanation_review_complete"] and not report["unresolved_disputes"]
    assert report["n_reviewers"] == 2  # independent raters; adjudicator is separately retained
    assert len(report["adjudications"]) == 1


def test_group_bootstrap_keeps_clustered_pairs_together():
    truth = [TruthRecord(p, "pick_up_object", "grasp", "position_error") for p in ("a", "b", "c", "d")]
    records = [PredictionRecord(pair_id=p, model_variant="main", predicted_failure_mode="position_error",
        predicted_subtask="grasp", explanation="diagnosis", evidence=[], status="ok", backend="hf") for p in ("a", "b")]
    indexed = index_predictions(PredictionFile(records=records), [t.pair_id for t in truth])
    cfg = EvalConfig(uncertainty=UncertaintyConfig(bootstrap_repeats=200, seed=723))
    groups = {"a": "0", "b": "0", "c": "1", "d": "1"}
    result = evaluate(truth, indexed, cfg, initial_condition_ids=groups)["variants"]["main"]["uncertainty"]
    assert result["n_groups"] == 2 and result["intervals"]["coverage"] == {"low": 0, "high": 1}
    assert result == evaluate(truth, indexed, cfg, initial_condition_ids=groups)["variants"]["main"]["uncertainty"]
    with pytest.raises(ValueError, match="missing initial-condition"):
        evaluate(truth, indexed, cfg, initial_condition_ids={"a": "0"})
