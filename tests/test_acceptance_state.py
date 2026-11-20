import pytest

from telemetry_reasoning.eval.acceptance import acceptance_state


def verified(backend="hf"):
    return {"backend": backend, "synthetic": backend == "stub", "real_generation_acceptance": backend == "hf",
            "request_coverage": {task: {"expected_requests": 12, "validated_fit_requests": 12,
                                       "context_refused_requests": 0, "full_request_acceptance": True}
                                 for task in ("pick_up_object", "transport_object")}}


def test_real_all_abstention_is_executed_without_diagnostic_coverage_or_review():
    state = acceptance_state(verified(), [{"status": "abstain"}] * 24)
    assert state["execution_acceptance"] == "passed"
    assert state["diagnostic_coverage"] == {"answered": 0, "intended": 24, "fraction": 0.0}
    assert not state["explanation_review_complete"]
    assert not state["diagnostic_quality_evaluated"]
    assert not state["final_study_complete"]


def test_stub_and_refusal_cannot_pass_real_execution():
    assert acceptance_state(verified("stub"), [{"status": "abstain"}] * 24)["execution_acceptance"] == "synthetic"
    report = verified()
    report["request_coverage"]["pick_up_object"].update(validated_fit_requests=11, context_refused_requests=1,
                                                       full_request_acceptance=False)
    result = acceptance_state(report, [{"status": "abstain"}] * 23 + [{"status": "error"}])
    assert result["execution_acceptance"] == "incomplete"
    with pytest.raises(ValueError): acceptance_state(report, [])
