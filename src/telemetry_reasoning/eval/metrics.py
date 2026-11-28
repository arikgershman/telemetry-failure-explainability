"""Deterministic scoring of failure-explanation predictions.

These metrics are proposed operational choices, not measures fixed by the proposal.

Definitions (per model variant, overall and per task)
    N                      ground-truth pairs in scope. Every one is scored.
    outcome                ok | abstain | error (model-reported), invalid
                           (record present but failed validation), missing
    coverage               ok / N;  abstain/error/invalid/missing rates likewise
    failure_mode_accuracy  correct predicted mode / N. Abstain, error, invalid
                           and missing count as incorrect.
    failed_subtask_accuracy  predicted_subtask == failed_subtask, / N
    joint_accuracy         both of the above
    per-class P/R/F1       F1 = 2TP / (2TP + FP + FN). FN includes abstentions
                           and missing predictions, so they are "missed true
                           classes". Abstentions are not predictions, so they
                           are never false positives.
    macro_f1               mean F1 over dataset labels with support > 0
    macro_f1_fixed_labels  mean F1 over all fixed dataset labels; a label with no
                           support and no predictions scores 0.0 (so absent
                           classes pull it down; prefer ``macro_f1`` on small sets)
    unsupported classes    ``excessive_speed`` is a valid label with no accepted
                           dataset examples. It keeps a per-class row (flagged
                           ``unsupported``) and a confusion row/column, so a
                           prediction of it is a false positive, but it is never
                           part of either macro average.
    evidence               cited evidence is looked up in the failure-only
                           input and compared numerically within tolerance
    resources              runtime/token/latency totals from sibling run manifests
                           (``--run-manifest``); ``null`` when a run did not log them.
                           Stub token counts are upper bounds, never tokenizer output.
    onset                  optional; needs a manifest injection timestamp AND a
                           defined prediction timestamp. Injection time,
                           observed divergence, and detection are different events.
"""

from __future__ import annotations

import json
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Collection, Iterable, Literal, Mapping, Optional, Sequence, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from telemetry_reasoning.eval.contracts import (
    DATASET_FAILURE_MODES,
    FAILURE_MODES,
    MODEL_VARIANTS,
    TASK_SUBTASKS,
    TASKS,
    UNSUPPORTED_FAILURE_MODES,
    ContractError,
    IndexedPredictions,
    InvalidLine,
    PredictionRecord,
)

DEFAULT_EVAL_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "eval.yaml"

NON_PREDICTION_COLUMNS = ("abstain", "error", "invalid", "missing")
OUTCOME_KINDS = ("ok", "abstain", "error", "invalid", "missing")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
class EvidenceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    timestamp_tol_s: float = Field(0.005, gt=0.0)
    value_atol: float = Field(1e-3, ge=0.0)
    value_rtol: float = Field(1e-2, ge=0.0)


class OnsetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = True
    timestamp_rule: Literal["latest_evidence_in_predicted_subtask"] = "latest_evidence_in_predicted_subtask"


class RubricConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    n_pairs: int = Field(10, ge=0)
    seed: int = Field(723, ge=0)
    exclude_backends: tuple[str, ...] = ("stub",)


class PlotConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    dpi: int = Field(150, ge=50)


class UncertaintyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    bootstrap_repeats: int = Field(0, ge=0, le=10000)
    seed: int = Field(723, ge=0)


class EvalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    expected_variants: tuple[str, ...] = ()
    min_n_for_reporting: int = Field(30, ge=1)
    evidence: EvidenceConfig = EvidenceConfig()
    onset: OnsetConfig = OnsetConfig()
    rubric: RubricConfig = RubricConfig()
    plots: PlotConfig = PlotConfig()
    uncertainty: UncertaintyConfig = UncertaintyConfig()

    @field_validator("expected_variants")
    @classmethod
    def _known_variants(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        _validate_variants(value)
        return value


def _validate_variants(variants: Sequence[str]) -> None:
    unknown = sorted(set(variants) - set(MODEL_VARIANTS))
    if unknown:
        raise ContractError(f"unknown model variant(s): {', '.join(unknown)}")
    if len(set(variants)) != len(variants):
        raise ContractError("duplicate model variants")


def load_eval_config(path: Union[str, Path, None] = None) -> EvalConfig:
    source = Path(path) if path is not None else DEFAULT_EVAL_CONFIG_PATH
    try:
        raw = yaml.safe_load(source.read_text())
    except yaml.YAMLError as exc:
        raise ValueError(f"{source}: invalid YAML: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ValueError(f"{source}: expected a mapping with an 'eval' section")
    extra = set(raw) - {"eval"}
    if extra:
        raise ValueError(f"{source}: unknown top-level keys: {sorted(extra)}")
    section = raw.get("eval")
    if not isinstance(section, Mapping):
        raise ValueError(f"{source}: missing 'eval' mapping")
    return EvalConfig.model_validate(dict(section))


# --------------------------------------------------------------------------- #
# Ground truth and the Track 2 sidecar manifest
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TruthRecord:
    pair_id: str
    task: str
    failed_subtask: str
    failure_mode: str


def _field(row: Any, name: str) -> Any:
    value = row[name] if isinstance(row, Mapping) else getattr(row, name)
    return getattr(value, "value", value)  # enums -> their string value


def truth_from_rows(rows: Iterable[Any]) -> list[TruthRecord]:
    """Convert ``MetadataRow`` objects (or mappings) into validated truth records."""
    out: list[TruthRecord] = []
    seen: set[str] = set()
    for row in rows:
        rec = TruthRecord(
            pair_id=str(_field(row, "pair_id")),
            task=str(_field(row, "task")),
            failed_subtask=str(_field(row, "failed_subtask")),
            failure_mode=str(_field(row, "failure_mode")),
        )
        if rec.task not in TASKS:
            raise ContractError(f"pair {rec.pair_id}: unknown task {rec.task!r}")
        if rec.failure_mode not in FAILURE_MODES:
            raise ContractError(f"pair {rec.pair_id}: unknown failure_mode {rec.failure_mode!r}")
        if rec.failed_subtask not in TASK_SUBTASKS[rec.task]:
            raise ContractError(
                f"pair {rec.pair_id}: failed_subtask {rec.failed_subtask!r} is not in the {rec.task} template"
            )
        if rec.pair_id in seen:
            raise ContractError(f"duplicate pair_id in metadata: {rec.pair_id}")
        seen.add(rec.pair_id)
        out.append(rec)
    return out


@dataclass(frozen=True)
class Manifest:
    splits: Mapping[str, str]
    injection_times: Mapping[str, float]
    initial_condition_ids: Mapping[str, str]


def load_manifest(path: Union[str, Path]) -> Manifest:
    """Read Track 2's sidecar ``manifest.json``.

    ASSUMED LAYOUT (adjust here if Track 2 differs)::

        {"pairs": {"000": {"split": "test", "injection_timestamp": 5.1, ...}}}

    ``pairs`` may also be a list of objects carrying ``pair_id``. Fields other
    than ``split`` and ``injection_timestamp`` are ignored.
    """
    data = json.loads(Path(path).read_text())
    pairs = data.get("pairs") if isinstance(data, Mapping) else None
    if isinstance(pairs, list):
        pairs = {str(item.get("pair_id")): item for item in pairs if isinstance(item, Mapping)}
    if not isinstance(pairs, Mapping):
        raise ContractError(f"{path}: expected a 'pairs' mapping (or list with pair_id)")
    splits: dict[str, str] = {}
    times: dict[str, float] = {}
    groups: dict[str, str] = {}
    for pid, info in pairs.items():
        if not isinstance(info, Mapping):
            raise ContractError(f"{path}: pair {pid!r} must map to an object")
        if "split" in info:
            splits[str(pid)] = str(info["split"])
        if info.get("initial_condition_id") is not None:
            groups[str(pid)] = str(info["initial_condition_id"])
        if info.get("injection_timestamp") is not None:
            ts = info["injection_timestamp"]
            if isinstance(ts, bool) or not isinstance(ts, (int, float)) or not math.isfinite(ts) or ts < 0:
                raise ContractError(f"{path}: pair {pid!r} has an invalid injection_timestamp")
            times[str(pid)] = float(ts)
    return Manifest(splits, times, groups)


# --------------------------------------------------------------------------- #
# Outcomes
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Outcome:
    kind: str  # one of OUTCOME_KINDS
    mode: Optional[str] = None
    subtask: Optional[str] = None
    record: Optional[PredictionRecord] = None


def _outcome(entry: Union[PredictionRecord, InvalidLine, None]) -> Outcome:
    if entry is None:
        return Outcome("missing")
    if isinstance(entry, InvalidLine):
        return Outcome("invalid")
    if entry.status == "ok":
        return Outcome("ok", entry.predicted_failure_mode, entry.predicted_subtask, entry)
    return Outcome(entry.status, record=entry)


def _rate(num: int, den: int) -> Optional[float]:
    return num / den if den else None


def _slice_metrics(pairs: Sequence[tuple[TruthRecord, Outcome]]) -> dict[str, Any]:
    n = len(pairs)
    kinds = {k: sum(1 for _, o in pairs if o.kind == k) for k in OUTCOME_KINDS}
    mode_ok = sum(1 for t, o in pairs if o.kind == "ok" and o.mode == t.failure_mode)
    sub_ok = sum(1 for t, o in pairs if o.kind == "ok" and o.subtask == t.failed_subtask)
    both_ok = sum(
        1
        for t, o in pairs
        if o.kind == "ok" and o.mode == t.failure_mode and o.subtask == t.failed_subtask
    )

    per_class: dict[str, dict[str, Any]] = {}
    for label in FAILURE_MODES:
        support = sum(1 for t, _ in pairs if t.failure_mode == label)
        predicted = sum(1 for _, o in pairs if o.kind == "ok" and o.mode == label)
        tp = sum(1 for t, o in pairs if t.failure_mode == label and o.kind == "ok" and o.mode == label)
        fp, fn = predicted - tp, support - tp
        per_class[label] = {
            "unsupported": label in UNSUPPORTED_FAILURE_MODES,
            "support": support,
            "included_in_macro_f1": label in DATASET_FAILURE_MODES and support > 0,
            "predicted": predicted,
            "tp": tp,
            "precision": _rate(tp, predicted),
            "recall": _rate(tp, support),
            "f1": _rate(2 * tp, 2 * tp + fp + fn),
        }

    present = [lab for lab in DATASET_FAILURE_MODES if per_class[lab]["support"] > 0]
    macro = statistics.fmean(per_class[lab]["f1"] for lab in present) if present else None
    macro_fixed = (
        statistics.fmean((per_class[lab]["f1"] or 0.0) for lab in DATASET_FAILURE_MODES) if n else None
    )

    columns = list(FAILURE_MODES) + list(NON_PREDICTION_COLUMNS)
    matrix = [[0] * len(columns) for _ in FAILURE_MODES]
    for t, o in pairs:
        col = o.mode if o.kind == "ok" else o.kind
        matrix[FAILURE_MODES.index(t.failure_mode)][columns.index(col)] += 1

    return {
        "n": n,
        "n_ok": kinds["ok"],
        "n_abstain": kinds["abstain"],
        "n_error": kinds["error"],
        "n_invalid": kinds["invalid"],
        "n_missing": kinds["missing"],
        "coverage": _rate(kinds["ok"], n),
        "answer_coverage": _rate(kinds["ok"], n),
        "conditional_failure_mode_accuracy": _rate(mode_ok, kinds["ok"]),
        "conditional_failed_subtask_accuracy": _rate(sub_ok, kinds["ok"]),
        "conditional_joint_accuracy": _rate(both_ok, kinds["ok"]),
        "full_cohort_joint_accuracy": _rate(both_ok, n),
        "abstain_rate": _rate(kinds["abstain"], n),
        "error_rate": _rate(kinds["error"], n),
        "invalid_rate": _rate(kinds["invalid"], n),
        "missing_rate": _rate(kinds["missing"], n),
        "failure_mode_accuracy": _rate(mode_ok, n),
        "failed_subtask_accuracy": _rate(sub_ok, n),
        "joint_accuracy": _rate(both_ok, n),
        "n_nonempty_explanations": sum(bool(o.record and o.record.explanation.strip()) for _, o in pairs),
        "explanation_coverage": _rate(sum(bool(o.record and o.record.explanation.strip()) for _, o in pairs), n),
        "macro_f1": macro,
        "macro_f1_labels": present,
        "macro_f1_fixed_labels": macro_fixed,
        "labels_absent": [lab for lab in FAILURE_MODES if per_class[lab]["support"] == 0],
        "unsupported_labels": list(UNSUPPORTED_FAILURE_MODES),
        "per_class": per_class,
        "confusion": {"labels": list(FAILURE_MODES), "columns": columns, "matrix": matrix},
    }


# --------------------------------------------------------------------------- #
# Evidence verification
# --------------------------------------------------------------------------- #
def index_view(view: Mapping[str, Any]) -> dict[str, list[Mapping[str, Any]]]:
    """Map subtask -> chronological retained failure samples of a failure-only view."""
    out: dict[str, list[Mapping[str, Any]]] = {}
    for node in view.get("subtasks", []):
        rows = [r for r in node.get("failure_samples", []) if isinstance(r, Mapping)]
        out[node.get("subtask")] = sorted(rows, key=lambda r: r["timestamp"])
    return out


def _values_close(cited: Any, observed: Any, cfg: EvidenceConfig) -> bool:
    a = list(cited) if isinstance(cited, (list, tuple)) else [cited]
    b = list(observed) if isinstance(observed, (list, tuple)) else [observed]
    return len(a) == len(b) and all(
        math.isclose(float(x), float(y), rel_tol=cfg.value_rtol, abs_tol=cfg.value_atol)
        for x, y in zip(a, b)
    )


def verify_evidence_item(
    item: Any, rows_by_subtask: Mapping[str, Sequence[Mapping[str, Any]]], cfg: EvidenceConfig
) -> Optional[str]:
    """Return ``None`` if supported, else the reason it is unsupported."""
    rows = rows_by_subtask.get(item.subtask)
    if not rows:
        return "subtask_not_in_input"
    nearest = min(rows, key=lambda r: abs(r["timestamp"] - item.timestamp))
    if abs(nearest["timestamp"] - item.timestamp) > cfg.timestamp_tol_s:
        return "no_sample_at_timestamp"
    if item.feature not in nearest:
        return "feature_not_in_sample"
    if not _values_close(item.value, nearest[item.feature], cfg):
        return "value_mismatch"
    return None


def _evidence_report(
    outcomes: Sequence[tuple[TruthRecord, Outcome]],
    views: Mapping[str, Mapping[str, Any]],
    cfg: EvidenceConfig,
    detail_limit: int = 100,
) -> dict[str, Any]:
    indexes: dict[str, dict[str, list[Mapping[str, Any]]]] = {}
    n_items = n_supported = n_unverifiable = 0
    by_reason: dict[str, int] = {}
    records_with_evidence = records_with_unsupported = ok_without_evidence = 0
    details: list[dict[str, Any]] = []
    for truth, outcome in outcomes:
        rec = outcome.record
        if rec is None:
            continue
        if outcome.kind == "ok" and not rec.evidence:
            ok_without_evidence += 1
        if not rec.evidence:
            continue
        records_with_evidence += 1
        view = views.get(truth.pair_id)
        if view is None:
            n_items += len(rec.evidence)
            n_unverifiable += len(rec.evidence)
            continue
        rows_by_subtask = indexes.setdefault(truth.pair_id, index_view(view))
        bad = 0
        for item in rec.evidence:
            n_items += 1
            reason = verify_evidence_item(item, rows_by_subtask, cfg)
            if reason is None:
                n_supported += 1
                continue
            bad += 1
            by_reason[reason] = by_reason.get(reason, 0) + 1
            if len(details) < detail_limit:
                details.append(
                    {
                        "pair_id": truth.pair_id,
                        "subtask": item.subtask,
                        "timestamp": item.timestamp,
                        "feature": item.feature,
                        "reason": reason,
                    }
                )
        records_with_unsupported += bool(bad)
    n_unsupported = sum(by_reason.values())
    return {
        "checked": True,
        "n_records_with_evidence": records_with_evidence,
        "n_ok_without_evidence": ok_without_evidence,
        "n_items": n_items,
        "n_supported": n_supported,
        "n_unsupported": n_unsupported,
        "n_unverifiable": n_unverifiable,
        "unsupported_by_reason": by_reason,
        "support_rate": _rate(n_supported, n_items - n_unverifiable),
        "n_records_with_unsupported": records_with_unsupported,
        "details": details,
    }


# --------------------------------------------------------------------------- #
# Onset (optional)
# --------------------------------------------------------------------------- #
def predicted_onset(record: PredictionRecord, rule: str = "latest_evidence_in_predicted_subtask") -> Optional[float]:
    """The defined prediction timestamp: latest evidence timestamp inside the predicted subtask.

    ``None`` unless the record is ``ok`` with a predicted subtask and at least
    one evidence item in it. This is a proxy chosen for comparability across
    variants, not a model-reported onset.
    """
    if rule != "latest_evidence_in_predicted_subtask":
        raise ValueError(f"unsupported onset rule {rule!r}")
    if record.status != "ok" or record.predicted_subtask is None:
        return None
    stamps = [e.timestamp for e in record.evidence if e.subtask == record.predicted_subtask]
    return max(stamps) if stamps else None


def _onset_report(
    outcomes: Sequence[tuple[TruthRecord, Outcome]],
    injection_times: Mapping[str, float],
    cfg: OnsetConfig,
) -> dict[str, Any]:
    with_ref = [(t, o) for t, o in outcomes if t.pair_id in injection_times]
    errors: list[float] = []
    for truth, outcome in with_ref:
        if outcome.kind != "ok" or outcome.record is None or outcome.subtask != truth.failed_subtask:
            continue  # onset is only meaningful for a correctly localized prediction
        pred = predicted_onset(outcome.record, cfg.timestamp_rule)
        if pred is not None:
            errors.append(pred - injection_times[truth.pair_id])
    return {
        "computed": True,
        "reference_kind": "manifest_injection_timestamp",
        "physical_failure_onset_evaluated": False,
        "timestamp_rule": cfg.timestamp_rule,
        "n_with_reference": len(with_ref),
        "n_scored": len(errors),
        "mean_error_s": statistics.fmean(errors) if errors else None,
        "mean_abs_error_s": statistics.fmean(abs(e) for e in errors) if errors else None,
        "median_abs_error_s": statistics.median(abs(e) for e in errors) if errors else None,
        "note": "legacy proxy: latest cited timestamp minus injection timestamp; this does not validate physical failure onset or detection latency",
    }


def grouped_uncertainty(
    pairs: Sequence[tuple[TruthRecord, Outcome]], initial_condition_ids: Mapping[str, str],
    *, repeats: int = 1000, seed: int = 723,
) -> dict[str, Any]:
    """Percentile bootstrap of entire (task, initial_condition_id) groups.

    Every pair/repeat in a sampled group is retained together. Missing group
    assignments fail rather than silently reverting to independent-pair draws.
    """
    if type(repeats) is not int or repeats < 1:
        raise ValueError("bootstrap repeats must be positive")
    groups: dict[tuple[str, str], list[tuple[TruthRecord, Outcome]]] = {}
    for truth, outcome in pairs:
        condition = initial_condition_ids.get(truth.pair_id)
        if not isinstance(condition, str) or not condition.strip():
            raise ValueError(f"missing initial-condition group for {truth.pair_id}")
        groups.setdefault((truth.task, condition), []).append((truth, outcome))
    names = ("coverage", "failure_mode_accuracy", "failed_subtask_accuracy", "joint_accuracy", "macro_f1")
    draws: dict[str, list[float]] = {name: [] for name in names}
    rng = random.Random(seed)
    keys = sorted(groups)
    for _ in range(repeats if keys else 0):
        sample = [pair for _ in keys for pair in groups[rng.choice(keys)]]
        metrics = _slice_metrics(sample)
        for name in names:
            if metrics[name] is not None:
                draws[name].append(metrics[name])
    intervals = {}
    for name, values in draws.items():
        values.sort()
        # Explicit nearest-rank percentile rule, deterministic on small fixtures.
        intervals[name] = {"low": values[max(0, math.ceil(0.025 * len(values)) - 1)] if values else None,
                           "high": values[max(0, math.ceil(0.975 * len(values)) - 1)] if values else None}
    return {"computed": bool(keys), "method": "group_percentile_bootstrap_nearest_rank_v1",
            "group_unit": "(task, initial_condition_id)", "n_groups": len(keys),
            "repeats": repeats, "seed": seed, "confidence": 0.95, "intervals": intervals}


def paired_grouped_delta_uncertainty(
    pairs_a: Sequence[tuple[TruthRecord, Outcome]],
    pairs_b: Sequence[tuple[TruthRecord, Outcome]],
    initial_condition_ids: Mapping[str, str],
    *,
    repeats: int = 1000,
    seed: int = 723,
) -> dict[str, Any]:
    """Paired cluster percentile bootstrap of (metric_b - metric_a) over shared groups."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError("bootstrap repeats must be positive")
    if len(pairs_a) != len(pairs_b) or any(
        ta != tb
        for (ta, _), (tb, _) in zip(pairs_a, pairs_b, strict=True)
    ):
        raise ValueError("paired bootstrap requires identical aligned truth cohorts")
    if len({(t.task, t.pair_id) for t, _ in pairs_a}) != len(pairs_a):
        raise ValueError("paired bootstrap truth cohort contains duplicate pairs")
    groups: dict[tuple[str, str], list[int]] = {}
    for idx, (truth, _) in enumerate(pairs_a):
        condition = initial_condition_ids.get(truth.pair_id)
        if not isinstance(condition, str) or not condition.strip():
            raise ValueError(f"missing initial-condition group for {truth.pair_id}")
        groups.setdefault((truth.task, condition), []).append(idx)
    names = (
        "coverage", "failure_mode_accuracy", "failed_subtask_accuracy",
        "joint_accuracy", "macro_f1", "abstain_rate", "error_rate",
    )
    obs_a, obs_b = _slice_metrics(pairs_a), _slice_metrics(pairs_b)
    draws: dict[str, list[float]] = {name: [] for name in names}
    rng = random.Random(seed)
    keys = sorted(groups)
    for _ in range(repeats if keys else 0):
        indices = [idx for _key in keys for idx in groups[rng.choice(keys)]]
        ma = _slice_metrics([pairs_a[idx] for idx in indices])
        mb = _slice_metrics([pairs_b[idx] for idx in indices])
        for name in names:
            va, vb = ma[name], mb[name]
            if va is not None and vb is not None:
                draws[name].append(vb - va)
    deltas = {}
    for name in names:
        va, vb = obs_a[name], obs_b[name]
        obs_delta = (vb - va) if (va is not None and vb is not None) else None
        vals = sorted(draws[name])
        low = vals[max(0, math.ceil(0.025 * len(vals)) - 1)] if vals else None
        high = vals[max(0, math.ceil(0.975 * len(vals)) - 1)] if vals else None
        deltas[name] = {
            "a": va,
            "b": vb,
            "delta": obs_delta,
            "low": low,
            "high": high,
            "ci_excludes_zero": (low is not None and high is not None and (low > 0 or high < 0)),
        }
    return {
        "computed": bool(keys),
        "method": "paired_group_percentile_bootstrap_nearest_rank_v1",
        "group_unit": "(task, initial_condition_id)",
        "n_groups": len(keys),
        "n_pairs": len(pairs_a),
        "repeats": repeats,
        "seed": seed,
        "confidence": 0.95,
        "deltas": deltas,
    }


def _completion_stats(
    outcomes: Sequence[tuple[TruthRecord, Outcome]],
    variant: str,
    completion_metadata: Optional[Mapping[tuple[str, str], Mapping[str, Any]]],
) -> dict[str, Any]:
    if not completion_metadata:
        return {"evaluated": False}
    matched = [
        (outcome, completion_metadata[(truth.pair_id, variant)])
        for truth, outcome in outcomes
        if (truth.pair_id, variant) in completion_metadata
    ]
    if not matched:
        return {"evaluated": False}
    natural = sum(1 for _, meta in matched if meta.get("explanation_termination") == "natural_model_choice")
    forced = sum(1 for _, meta in matched if meta.get("explanation_termination") == "forced_budget_closure")
    other = len(matched) - natural - forced
    by_status: dict[str, dict[str, int]] = {}
    output_tokens = [meta["output_tokens"] for _, meta in matched if type(meta.get("output_tokens")) is int]
    for outcome, meta in matched:
        bucket = by_status.setdefault(outcome.kind, {"natural_model_choice": 0, "forced_budget_closure": 0, "other": 0})
        term = meta.get("explanation_termination")
        if term in ("natural_model_choice", "forced_budget_closure"):
            bucket[term] += 1
        else:
            bucket["other"] += 1
    return {
        "evaluated": True,
        "n_tracked": len(matched),
        "n_intended": len(outcomes),
        "n_untracked": len(outcomes) - len(matched),
        "natural_model_choice": natural,
        "forced_budget_closure": forced,
        "other": other,
        "natural_rate": _rate(natural, len(matched)),
        "forced_rate": _rate(forced, len(matched)),
        "by_status": by_status,
        "mean_output_tokens": (sum(output_tokens) / len(output_tokens)) if output_tokens else None,
        "max_output_tokens": max(output_tokens) if output_tokens else None,
    }


# --------------------------------------------------------------------------- #
# Run manifests: provenance and resource usage
# --------------------------------------------------------------------------- #
# Two sibling-manifest layouts are understood:
#   * single-variant (Baseline 1, ``scripts/run_baseline.py``): ``model_variant``,
#     ``backend``, ``n_inputs``, ``runtime_s`` (whole-run wall time, no per-pair data)
#   * multi-variant (Track 5, ``scripts/run_llm.py``): ``variants`` plus one entry per
#     request in ``requests`` with ``pair_id``, ``model_variant``, ``input_tokens``,
#     ``output_tokens``, ``token_count_method`` and ``latency_s``. Its top-level
#     ``runtime_s`` covers every variant together, so it is reported as a shared run
#     time and never split across variants.
# Anything absent stays ``None``; nothing is estimated here.
ManifestSource = tuple[str, Mapping[str, Any]]  # (source path/name, parsed JSON)


def _count(value: Any) -> Optional[int]:
    """A non-negative whole number, else ``None`` (bools and non-finite values are rejected)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return int(value) if value >= 0 and float(value).is_integer() else None


def _seconds(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        return None
    return float(value)


def _manifest_variants(source: str, manifest: Mapping[str, Any]) -> tuple[str, list[str]]:
    """Return ``(layout, variants)`` where layout is ``single`` or ``multi``."""
    if not isinstance(manifest, Mapping):
        raise ContractError(f"{source}: run manifest must be a JSON object")
    has_requests = "requests" in manifest
    if has_requests and not isinstance(manifest.get("requests"), list):
        raise ContractError(f"{source}: run-manifest requests must be a list")

    if "variants" in manifest:
        names = manifest.get("variants")
        if not isinstance(names, list) or not names or not all(isinstance(v, str) for v in names):
            raise ContractError(f"{source}: run-manifest variants must be a nonempty list of strings")
        if len(set(names)) != len(names):
            raise ContractError(f"{source}: duplicate run-manifest variants")
        if "model_variant" in manifest and names != [manifest["model_variant"]]:
            raise ContractError(f"{source}: conflicting model_variant and variants declarations")
        layout = "multi" if (has_requests or "model_variant" not in manifest) else "single"
    elif has_requests:
        names = sorted({r.get("model_variant") for r in manifest["requests"] if isinstance(r, Mapping)})
        layout = "multi"
    elif "model_variant" in manifest:
        names, layout = [manifest["model_variant"]], "single"
    else:
        raise ContractError(
            f"{source}: unrecognized run manifest (expected 'model_variant' or a 'requests' list)"
        )

    bad = [n for n in names if not isinstance(n, str) or n not in MODEL_VARIANTS]
    if bad or not names:
        raise ContractError(f"{source}: run manifest names unknown model variant(s): {bad or names}")
    return layout, list(names)


def _claim(claimed: dict[str, str], variant: str, source: str) -> None:
    if variant in claimed:
        raise ContractError(
            f"duplicate run manifest for {variant}: run manifests {claimed[variant]} and {source} "
            f"both describe variant {variant!r}; evaluate one run per variant (keep real and stub runs apart)"
        )
    claimed[variant] = source


def run_manifest_provenance(manifests: Sequence[ManifestSource]) -> dict[str, dict[str, Any]]:
    """Provenance per variant for ``metrics.json``.

    A single-variant manifest is embedded whole. A multi-variant manifest retains
    all run-level metadata while omitting the per-request ``requests`` array (which
    belongs to ``summarize_run_manifests``), so one run shared by three variants
    does not triple the report. Two manifests for the same variant raise ``ContractError``.
    """
    out: dict[str, dict[str, Any]] = {}
    claimed: dict[str, str] = {}
    for source, manifest in manifests:
        layout, variants = _manifest_variants(source, manifest)
        for variant in variants:
            _claim(claimed, variant, source)
            if layout == "single":
                out[variant] = {**manifest, "source_manifest": source}
            else:
                out[variant] = {
                    **{k: v for k, v in manifest.items() if k != "requests"},
                    "source_manifest": source,
                    "shared_with_variants": variants,
                }
    return out


def _resource_record(**fields: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "reported": True, "source_manifest": None, "backend": None, "synthetic": None, "scope": None,
        "n_requests": 0, "n_requests_in_run": None, "n_with_tokens": 0, "n_invalid_resource_fields": 0,
        "input_tokens_total": None, "output_tokens_total": None,
        "input_tokens_mean": None, "output_tokens_mean": None, "token_count_methods": [],
        "n_with_latency": 0, "latency_s_total": None, "latency_s_mean": None,
        "run_runtime_s": None, "note": "",
    }
    base.update(fields)
    return base


def summarize_run_manifests(
    manifests: Sequence[ManifestSource], in_scope_pairs: Optional[Collection[str]] = None
) -> dict[str, dict[str, Any]]:
    """Runtime/token/latency totals per variant.

    ``in_scope_pairs`` restricts multi-variant request records to the pairs being
    scored (for example one split). A single-variant manifest has no per-pair
    data, so its ``scope`` is ``whole_run``. Token totals cover only requests that
    logged both counts (``n_with_tokens``); malformed fields are counted in
    ``n_invalid_resource_fields`` rather than silently treated as zero.
    """
    out: dict[str, dict[str, Any]] = {}
    claimed: dict[str, str] = {}
    scope_set = set(in_scope_pairs) if in_scope_pairs is not None else None
    for source, manifest in manifests:
        layout, variants = _manifest_variants(source, manifest)
        backend = manifest.get("backend") if isinstance(manifest.get("backend"), str) else None
        synthetic = manifest.get("synthetic") if isinstance(manifest.get("synthetic"), bool) else (
            None if backend is None else backend == "stub"
        )
        run_runtime = _seconds(manifest.get("runtime_s"))
        for variant in variants:
            _claim(claimed, variant, source)

        if layout == "single":
            n_inputs = _count(manifest.get("n_inputs"))
            out[variants[0]] = _resource_record(
                source_manifest=source, backend=backend, synthetic=synthetic, scope="whole_run",
                n_requests=n_inputs or 0, n_requests_in_run=n_inputs, run_runtime_s=run_runtime,
                note="whole-run wall time for every input; no per-pair or token data in this manifest",
            )
            continue

        requests = manifest.get("requests") or []
        for variant in variants:
            mine = [
                r for r in requests
                if isinstance(r, Mapping) and r.get("model_variant") == variant
            ]
            kept = [r for r in mine if scope_set is None or str(r.get("pair_id")) in scope_set]
            in_tok, out_tok, lat, methods, invalid = [], [], [], set(), 0
            for r in kept:
                a, b = _count(r.get("input_tokens")), _count(r.get("output_tokens"))
                if (r.get("input_tokens") is not None and a is None) or (r.get("output_tokens") is not None and b is None):
                    invalid += 1
                if a is not None and b is not None:
                    in_tok.append(a)
                    out_tok.append(b)
                    if isinstance(r.get("token_count_method"), str):
                        methods.add(r["token_count_method"])
                t = _seconds(r.get("latency_s"))
                if r.get("latency_s") is not None and t is None:
                    invalid += 1
                if t is not None:
                    lat.append(t)
            out[variant] = _resource_record(
                source_manifest=source, backend=backend, synthetic=synthetic,
                scope="in_scope_requests" if scope_set is not None else "all_requests",
                n_requests=len(kept), n_requests_in_run=len(mine),
                n_with_tokens=len(in_tok), n_invalid_resource_fields=invalid,
                input_tokens_total=sum(in_tok) if in_tok else None,
                output_tokens_total=sum(out_tok) if out_tok else None,
                input_tokens_mean=statistics.fmean(in_tok) if in_tok else None,
                output_tokens_mean=statistics.fmean(out_tok) if out_tok else None,
                token_count_methods=sorted(methods),
                n_with_latency=len(lat),
                latency_s_total=sum(lat) if lat else None,
                latency_s_mean=statistics.fmean(lat) if lat else None,
                run_runtime_s=run_runtime,
                note=(
                    "latency_s is each request's own latency; run_runtime_s is shared by all variants in the run"
                    + ("; token counts are upper bounds, not tokenizer output" if "utf8_bytes_upper_bound" in methods else "")
                ),
            )
    return out


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def evaluate(
    truth: Sequence[TruthRecord],
    indexed: IndexedPredictions,
    cfg: EvalConfig,
    *,
    variants: Optional[Sequence[str]] = None,
    views: Optional[Mapping[str, Mapping[str, Any]]] = None,
    injection_times: Optional[Mapping[str, float]] = None,
    initial_condition_ids: Optional[Mapping[str, str]] = None,
    completion_metadata: Optional[Mapping[tuple[str, str], Mapping[str, Any]]] = None,
    resources: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    """Score every variant against ``truth``. All truth pairs are scored for every variant.

    ``resources`` is the output of ``summarize_run_manifests``; it is attached
    per variant and never changes a score.
    """
    in_scope = {t.pair_id for t in truth}
    chosen = list(variants) if variants else sorted(set(cfg.expected_variants) | set(indexed.variants))
    _validate_variants(chosen)
    tasks_present = [task for task in TASKS if any(t.task == task for t in truth)]

    result: dict[str, Any] = {
        "report_schema_version": 2,
        "n_truth_pairs": len(truth),
        "labels": list(FAILURE_MODES),
        "unsupported_labels": list(UNSUPPORTED_FAILURE_MODES),
        "variants": {},
        "predictions_outside_scope": sum(1 for pid, _ in indexed.by_key if pid not in in_scope),
        "unattributable_invalid_lines": {
            "count": len(indexed.unattributable),
            "examples": [
                {"source": b.source, "line": b.line_no, "message": b.message} for b in indexed.unattributable[:20]
            ],
        },
        "warnings": [],
    }

    unsupported_truth = [t.pair_id for t in truth if t.failure_mode in UNSUPPORTED_FAILURE_MODES]
    if unsupported_truth:
        result["warnings"].append(
            f"{len(unsupported_truth)} ground-truth pair(s) carry an unsupported failure mode "
            f"({', '.join(UNSUPPORTED_FAILURE_MODES)}); reported per class but excluded from macro-F1"
        )

    for variant in chosen:
        outcomes = [(t, _outcome(indexed.by_key.get((t.pair_id, variant)))) for t in truth]
        backends = sorted({o.record.backend for _, o in outcomes if o.record is not None})
        slices = {"all": _slice_metrics(outcomes)}
        for task in tasks_present:
            slices[task] = _slice_metrics([(t, o) for t, o in outcomes if t.task == task])
        completeness = _completion_stats(outcomes, variant, completion_metadata)

        entry: dict[str, Any] = {
            "backends": backends,
            "synthetic": "stub" in backends,
            "resources": dict(resources[variant]) if resources and variant in resources else {"reported": False},
            "execution_acceptance": "not_assessed_by_metrics",
            "request_coverage": _rate(sum(o.record is not None for _, o in outcomes), len(outcomes)),
            "diagnostic_quality_evaluated": bool(truth),
            "explanation_review_complete": False,
            "explanation_completeness_evaluated": bool(completeness.get("evaluated")),
            "explanation_completeness": completeness,
            "uncertainty": (grouped_uncertainty(outcomes, initial_condition_ids or {},
                            repeats=cfg.uncertainty.bootstrap_repeats, seed=cfg.uncertainty.seed)
                            if cfg.uncertainty.bootstrap_repeats else {"computed": False}),
            "slices": slices,
            "evidence": _evidence_report(outcomes, views, cfg.evidence) if views is not None else {"checked": False},
            "onset": (
                _onset_report(outcomes, injection_times, cfg.onset)
                if (cfg.onset.enabled and injection_times)
                else {"computed": False}
            ),
        }
        result["variants"][variant] = entry
        for name, sl in slices.items():
            if sl["n"] < cfg.min_n_for_reporting:
                result["warnings"].append(
                    f"{variant}/{name}: n={sl['n']} is below {cfg.min_n_for_reporting}; "
                    "treat as a plumbing check, not an accuracy estimate"
                )
        if entry["synthetic"]:
            result["warnings"].append(f"{variant}: stub backend present; results are SYNTHETIC, not model output")
        res_backend = entry["resources"].get("backend")
        if res_backend and backends and res_backend not in backends:
            result["warnings"].append(
                f"{variant}: run manifest backend {res_backend!r} does not match prediction backend(s) {backends}"
            )
    for variant in sorted(set(resources or {}) - set(chosen)):
        result["warnings"].append(f"run manifest describes variant {variant!r}, which has no scored predictions")
    if result["unattributable_invalid_lines"]["count"]:
        result["warnings"].append(
            f"{result['unattributable_invalid_lines']['count']} invalid prediction line(s) could not be tied to a pair"
        )
    return result


# --------------------------------------------------------------------------- #
# Flat reports
# --------------------------------------------------------------------------- #
_CSV_COLUMNS = (
    "n",
    "n_ok",
    "n_abstain",
    "n_error",
    "n_invalid",
    "n_missing",
    "coverage",
    "conditional_failure_mode_accuracy",
    "conditional_failed_subtask_accuracy",
    "conditional_joint_accuracy",
    "explanation_coverage",
    "abstain_rate",
    "error_rate",
    "invalid_rate",
    "missing_rate",
    "failure_mode_accuracy",
    "failed_subtask_accuracy",
    "joint_accuracy",
    "macro_f1",
    "macro_f1_fixed_labels",
)

_RESOURCE_COLUMNS = ("input_tokens_total", "output_tokens_total", "latency_s_total", "latency_s_mean", "run_runtime_s")


def metrics_rows(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One row per (variant, slice) for ``metrics.csv``."""
    rows = []
    for variant, entry in result["variants"].items():
        for name, sl in entry["slices"].items():
            row = {"model_variant": variant, "task": name, "synthetic": entry["synthetic"]}
            row.update({col: sl[col] for col in _CSV_COLUMNS})
            ev = entry["evidence"]
            row["evidence_support_rate"] = ev.get("support_rate") if name == "all" and ev.get("checked") else None
            res = entry.get("resources", {}) if name == "all" else {}
            for col in _RESOURCE_COLUMNS:
                row[col] = res.get(col)
            rows.append(row)
    return rows


def confusion_rows(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Long-format confusion counts for ``confusion.csv``."""
    rows = []
    for variant, entry in result["variants"].items():
        for name, sl in entry["slices"].items():
            conf = sl["confusion"]
            for i, true_label in enumerate(conf["labels"]):
                for j, column in enumerate(conf["columns"]):
                    rows.append(
                        {
                            "model_variant": variant,
                            "task": name,
                            "true_label": true_label,
                            "predicted": column,
                            "count": conf["matrix"][i][j],
                        }
                    )
    return rows


def _pct(x: Optional[float]) -> str:
    return "  n/a" if x is None else f"{100 * x:5.1f}%"


def _resource_line(res: Mapping[str, Any]) -> str:
    if not res.get("reported"):
        return "not reported (pass --run-manifest)"
    parts = []
    if res.get("input_tokens_total") is not None:
        methods = ", ".join(res.get("token_count_methods") or []) or "method not stated"
        parts.append(f"tokens in/out {res['input_tokens_total']}/{res['output_tokens_total']} ({methods})")
    else:
        parts.append("no token counts logged")
    if res.get("latency_s_total") is not None:
        parts.append(f"request latency {res['latency_s_total']:.3f} s over {res['n_with_latency']} request(s)")
    if res.get("run_runtime_s") is not None:
        parts.append(f"run wall time {res['run_runtime_s']:.3f} s ({res['scope']})")
    return "; ".join(parts)


def format_summary(result: Mapping[str, Any]) -> str:
    lines = [f"Evaluated {result['n_truth_pairs']} ground-truth pair(s)."]
    for variant, entry in result["variants"].items():
        banner = "  [SYNTHETIC: stub backend, not model output]" if entry["synthetic"] else ""
        lines.append(f"\n{variant}{banner}")
        lines.append(f"  {'slice':<18}{'n':>5}{'mode acc':>10}{'macroF1':>9}{'subtask':>9}{'coverage':>10}{'abstain':>9}")
        for name, sl in entry["slices"].items():
            lines.append(
                f"  {name:<18}{sl['n']:>5}{_pct(sl['failure_mode_accuracy']):>10}{_pct(sl['macro_f1']):>9}"
                f"{_pct(sl['failed_subtask_accuracy']):>9}{_pct(sl['coverage']):>10}{_pct(sl['abstain_rate']):>9}"
            )
            if sl["labels_absent"]:
                lines.append(
                    f"    {name}: zero-support labels (excluded from macroF1): "
                    + ", ".join(sl["labels_absent"])
                )
        ev = entry["evidence"]
        if ev.get("checked"):
            lines.append(
                f"  evidence: {ev['n_supported']}/{ev['n_items'] - ev['n_unverifiable']} items supported"
                f" ({ev['n_unsupported']} unsupported, {ev['n_unverifiable']} unverifiable)"
            )
        lines.append(f"  resources: {_resource_line(entry.get('resources', {}))}")
    for warning in result["warnings"]:
        lines.append(f"WARNING: {warning}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Blinded human rubric
# --------------------------------------------------------------------------- #
RUBRIC_COLUMNS = (
    "item_id",
    "task",
    "reference_failure_mode",
    "reference_failed_subtask",
    "explanation",
    "status",
    "predicted_failure_mode",
    "predicted_subtask",
    "evidence",
    "n_cited_evidence",
    "causal_correctness_1to5",
    "evidence_support_1to5",
    "clarity_1to5",
    "factual_consistency_1to5",
    "unsupported_claims_1to5",
    "abstention_appropriateness_1to5",
    "completeness_1to5",
    "notes",
)


def build_blinded_rubric(
    truth: Sequence[TruthRecord],
    indexed: IndexedPredictions,
    variants: Sequence[str],
    cfg: RubricConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Sample pairs (seeded), include every eligible variant's explanation, hide variant/backend.

    Returns ``(rows, key)``. Nonempty ``ok`` and ``abstain`` explanations from non-excluded backends are
    eligible, so stub output never reaches human raters. ``key`` maps each
    ``item_id`` back to ``(pair_id, model_variant, backend)`` and must be kept
    away from raters until scoring is complete.
    """

    def eligible(pair_id: str, variant: str) -> Optional[PredictionRecord]:
        entry = indexed.by_key.get((pair_id, variant))
        if isinstance(entry, PredictionRecord) and entry.status in {"ok", "abstain"} and entry.explanation.strip() and entry.backend not in cfg.exclude_backends:
            return entry
        return None

    by_id = {t.pair_id: t for t in truth}
    pool = sorted(pid for pid in by_id if any(eligible(pid, v) for v in variants))
    rng = random.Random(cfg.seed)
    chosen = rng.sample(pool, min(cfg.n_pairs, len(pool)))
    items = [(pid, v, eligible(pid, v)) for pid in sorted(chosen) for v in sorted(variants) if eligible(pid, v)]
    rng.shuffle(items)

    rows, key = [], []
    for i, (pid, variant, rec) in enumerate(items, start=1):
        item_id = f"R{i:03d}"
        t = by_id[pid]
        rows.append(
            {
                "item_id": item_id,
                "task": t.task,
                "reference_failure_mode": t.failure_mode,
                "reference_failed_subtask": t.failed_subtask,
                "explanation": rec.explanation,
                "status": rec.status,
                "predicted_failure_mode": rec.predicted_failure_mode,
                "predicted_subtask": rec.predicted_subtask,
                "evidence": json.dumps([item.model_dump(mode="json") for item in rec.evidence], sort_keys=True),
                "n_cited_evidence": len(rec.evidence),
                "causal_correctness_1to5": "",
                "evidence_support_1to5": "",
                "clarity_1to5": "",
                "factual_consistency_1to5": "",
                "unsupported_claims_1to5": "",
                "abstention_appropriateness_1to5": "",
                "completeness_1to5": "",
                "notes": "",
            }
        )
        key.append({"item_id": item_id, "pair_id": pid, "model_variant": variant, "backend": rec.backend})
    return rows, key
