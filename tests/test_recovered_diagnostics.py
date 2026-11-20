import copy
import json

import pytest

from telemetry_reasoning.sim.audit_observed_outcomes import observed_goal
from telemetry_reasoning.sim.clock_alignment import load_aligned_clocks
from test_dataset_acceptance import tiny_batch  # noqa: F401


def aligned_record(batch):
    value = json.loads((batch / "pick_up_object/diagnostics.jsonl").read_text())
    value["clock_alignment_source"] = "verified_nominal_replay"
    for role in ("nominal", "injected"):
        value[role]["telemetry_start_sim_s"] = 0.
    value["injected"]["failure"]["first_activation_csv_s"] = 5.6
    return value


def test_nominal_derived_clock_is_diagnostic_not_an_onset_reference(tiny_batch, tmp_path):
    value = aligned_record(tiny_batch)
    path = tmp_path / "aligned.jsonl"
    path.write_text(json.dumps(value) + "\n")
    result = load_aligned_clocks(tiny_batch / "pick_up_object", path)[value["pair_id"]]
    assert result["recovered_injection_timestamp"] == 5.6
    assert result["origin_basis"] == "verified_nominal_replay"
    assert result["clock_origin_verified"] is False
    assert "injection_timestamp" not in result


def test_changed_recovery_arithmetic_is_rejected(tiny_batch, tmp_path):
    value = aligned_record(tiny_batch)
    value["injected"]["failure"]["first_activation_csv_s"] += .1
    path = tmp_path / "aligned.jsonl"
    path.write_text(json.dumps(value) + "\n")
    with pytest.raises(ValueError, match="CSV injection time"):
        load_aligned_clocks(tiny_batch / "pick_up_object", path)


def test_sampled_goal_thresholds_remain_geometric_only():
    assert observed_goal("pick_up_object", [0., 0., .4], [0., 0., .53])[0]
    assert observed_goal("transport_object", [0., 0., .4], [0., .15, .427])[0]
    assert not observed_goal("transport_object", [0., 0., .4], [0., .25, .427])[0]
    with pytest.raises(ValueError): observed_goal("unknown", [0, 0, 0], [0, 0, 1])
