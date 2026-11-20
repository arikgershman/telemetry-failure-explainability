"""Versioned, lossless model-facing encodings of already authorized BT views.

This is serialization only: no rounding, sample selection, inference, or labels.
Consumers keep the expanded allowed view for citation validation and constraints.
"""
from __future__ import annotations

import copy
import json
from typing import Any

from telemetry_reasoning.schemas import TelemetryFeature

LEGACY = "legacy_json_v1"
COLUMNAR = "telemetry_columnar_v1"
SERIALIZATIONS = (LEGACY, COLUMNAR)
SAMPLE_COLUMNS = ("timestamp", *(feature.value for feature in TelemetryFeature))
COMPACT_INSTRUCTIONS = (
    "Serialization telemetry_columnar_v1: view is the original Behavior Tree. "
    "Within each stage, failure_samples and success_samples are row arrays in "
    "sample_columns order. Each row inherits subtask from its enclosing stage. "
    "Every timestamp, scalar and vector is an original observation; empty arrays "
    "mean no observations. Other fields keep their stated meanings.\n"
)


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate serialization key: {key}")
        result[key] = value
    return result


def _reject(value):
    raise ValueError(f"nonfinite serialization number: {value}")


def compact_view(payload: dict[str, Any]) -> dict[str, Any]:
    """Declare telemetry columns once; preserve every non-sample field exactly."""
    view = copy.deepcopy(payload)
    if not isinstance(view.get("subtasks"), list):
        raise ValueError("view must contain subtasks")
    for node in view["subtasks"]:
        for field in ("failure_samples", "success_samples"):
            if field not in node:
                continue
            rows = node[field]
            if not isinstance(rows, list):
                raise ValueError("sample collections must be arrays")
            compact = []
            for row in rows:
                if (not isinstance(row, dict) or set(row) != {*SAMPLE_COLUMNS, "subtask"}
                        or row["subtask"] != node["subtask"]):
                    raise ValueError("samples must have exact telemetry columns and enclosing subtask")
                compact.append([row[name] for name in SAMPLE_COLUMNS])
            node[field] = compact
    result = {"serialization": COLUMNAR, "sample_columns": list(SAMPLE_COLUMNS), "view": view}
    # JSON equality also distinguishes numeric representation (e.g. -0.0/0.0,
    # int/float), beyond Python's looser container equality.
    if canonical_json(expand_view(result)) != canonical_json(payload):
        raise ValueError("compact serialization failed exact semantic round-trip")
    return result


def expand_view(encoded: dict[str, Any]) -> dict[str, Any]:
    if (not isinstance(encoded, dict) or set(encoded) != {"serialization", "sample_columns", "view"}
            or encoded["serialization"] != COLUMNAR
            or encoded["sample_columns"] != list(SAMPLE_COLUMNS)):
        raise ValueError("unsupported or malformed compact serialization")
    view = copy.deepcopy(encoded["view"])
    if not isinstance(view, dict) or not isinstance(view.get("subtasks"), list):
        raise ValueError("compact view must contain subtasks")
    for node in view["subtasks"]:
        for field in ("failure_samples", "success_samples"):
            if field not in node:
                continue
            if not isinstance(node[field], list):
                raise ValueError("compact sample collections must be arrays")
            rows = []
            for values in node[field]:
                if not isinstance(values, list) or len(values) != len(SAMPLE_COLUMNS):
                    raise ValueError("compact sample row has wrong width")
                rows.append({"subtask": node["subtask"], **dict(zip(SAMPLE_COLUMNS, values))})
            node[field] = rows
    canonical_json(view)  # Reject nonfinite or non-JSON values on direct calls.
    return view


def serialize_view(payload: dict[str, Any], version: str = LEGACY) -> str:
    if version not in SERIALIZATIONS:
        raise ValueError(f"unsupported prompt serialization: {version!r}")
    return canonical_json(payload if version == LEGACY else compact_view(payload))


def deserialize_view(text: str, version: str = LEGACY) -> dict[str, Any]:
    if version not in SERIALIZATIONS:
        raise ValueError(f"unsupported prompt serialization: {version!r}")
    value = json.loads(text, object_pairs_hook=_unique, parse_constant=_reject)
    if not isinstance(value, dict):
        raise ValueError("serialized view must be an object")
    canonical_json(value)  # Also rejects overflowed JSON exponents (e.g. 1e999).
    return value if version == LEGACY else expand_view(value)
