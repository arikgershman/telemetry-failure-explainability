"""Versioned execution/quality state, separate from historical acceptance flags."""
from collections import Counter


def acceptance_state(verification, predictions, *, diagnostic_quality_evaluated=False):
    """Describe independently verified execution without promoting abstentions.

    Call only after the source/settings/completion verifier. This summary neither
    supplies missing review nor certifies a dataset or an optimizer run.
    """
    coverage = verification["request_coverage"]
    expected = sum(row["expected_requests"] for row in coverage.values())
    validated = sum(row["validated_fit_requests"] for row in coverage.values())
    refused = sum(row["context_refused_requests"] for row in coverage.values())
    counts = Counter(row["status"] for row in predictions)
    if len(predictions) != expected or set(counts) - {"ok", "abstain", "error"}:
        raise ValueError("acceptance summary requires every intended validated prediction")
    real = verification["backend"] == "hf" and verification.get("synthetic") is False
    passed = (real and verification.get("real_generation_acceptance") is True
              and validated == expected and expected > 0 and not refused
              and not counts["error"] and all(row["full_request_acceptance"] for row in coverage.values()))
    return {"acceptance_version": 2,
            "execution_acceptance": "passed" if passed else "incomplete" if real else "synthetic",
            "request_coverage": {"expected": expected, "validated_generation": validated,
                                 "context_refused": refused, "status_counts": dict(counts)},
            "diagnostic_coverage": {"answered": counts["ok"], "intended": expected,
                                    "fraction": counts["ok"] / expected if expected else None},
            "diagnostic_quality_evaluated": bool(diagnostic_quality_evaluated),
            "explanation_review_complete": False,
            "dataset_certification": "not_established_by_model_execution",
            "optimizer_acceptance": "not_established_by_model_execution",
            "final_study_complete": False}
