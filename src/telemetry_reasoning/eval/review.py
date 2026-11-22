"""Immutable, blinded explanation packets and validation of supplied human ratings.

Export creates no ratings. Import retains named reviewer assertions; it cannot
establish the identity of the person behind an identifier or certify their work.
Only blinded.jsonl and ratings_template.jsonl should be sent to reviewers.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import tempfile
from typing import Any, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator

from telemetry_reasoning.eval.contracts import IndexedPredictions
from telemetry_reasoning.eval.metrics import RubricConfig, TruthRecord, build_blinded_rubric


SCORES = ("factual_consistency", "unsupported_claims", "evidence_support",
          "abstention_appropriateness", "causal_support", "clarity_completeness")


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def fingerprint(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError(f"source must be a regular, unaliased file: {path}")
    raw = path.read_bytes()
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw)}


def check_sources(sources: Sequence[Mapping[str, Any]]) -> None:
    for source in sources:
        actual = fingerprint(source["path"])
        if any(actual[key] != source[key] for key in ("sha256", "size_bytes")):
            raise ValueError(f"source changed since review export: {source['path']}")


def _unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def loads(raw: str | bytes) -> Any:
    def reject(value: str) -> None:
        raise ValueError(f"non-finite JSON constant: {value}")
    return json.loads(raw, object_pairs_hook=_unique, parse_constant=reject)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    values = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{number}: expected a JSON object")
        values.append(value)
    return values


def publish_packet(output: str | Path, manifest: dict[str, Any], artifacts: Mapping[str, Any]) -> dict[str, Any]:
    """Publish a new directory only after all original inputs still agree."""
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError("output must be a fresh directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        manifest = {**manifest, "artifacts": {}}
        for name, value in artifacts.items():
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            raw = ("".join(canonical(row) + "\n" for row in value) if name.endswith(".jsonl")
                   else canonical(value) + "\n").encode("utf-8")
            path.write_bytes(raw)
            manifest["artifacts"][name] = {"sha256": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw)}
        check_sources(manifest["sources"])
        (stage / "packet_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if output.exists() or output.is_symlink():
            raise ValueError("output appeared during export")
        os.rename(stage, output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return manifest


def verify_packet(root: str | Path, kind: str) -> dict[str, Any]:
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("packet must be a real directory")
    manifest = loads((root / "packet_manifest.json").read_bytes())
    if manifest.get("schema_version") != 1 or manifest.get("kind") != kind:
        raise ValueError("unsupported review packet")
    check_sources(manifest["sources"])
    for name, expected in manifest["artifacts"].items():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("unsafe packet artifact")
        actual = fingerprint(root / name)
        if any(actual[key] != expected[key] for key in ("sha256", "size_bytes")):
            raise ValueError(f"review packet artifact changed: {name}")
    return manifest


def require_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be nonempty")
    return value


def require_review_time(value: str) -> str:
    require_text(value, "reviewed_at")
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("reviewed_at must be ISO-8601") from exc
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ValueError("reviewed_at requires an explicit timezone")
    return value


def export_explanation_packet(
    truth: Sequence[TruthRecord], indexed: IndexedPredictions, variants: Sequence[str],
    output_dir: str | Path, *, source_files: Sequence[str | Path],
    run_files: Sequence[str | Path], views: Mapping[str, Mapping[str, Any]],
    config: RubricConfig | None = None, min_raters: int = 1, disagreement_range: int = 2,
    model_prompts: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Export a seeded fixed sample, including genuine abstention explanations.

    Views must be failure-only inputs. They give reviewers observations without
    exposing pair IDs, backend identity or perturbation/storage metadata.
    """
    if min_raters < 1 or disagreement_range not in range(1, 5):
        raise ValueError("invalid declared review policy")
    if not source_files or not run_files:
        raise ValueError("prediction/input and run source files are required")
    sources = [fingerprint(p) for p in dict.fromkeys([*source_files, *run_files])]
    run_hash = digest([fingerprint(p) for p in run_files])
    cfg = config or RubricConfig()
    rows, keys = build_blinded_rubric(truth, indexed, variants, cfg)
    packet_id = digest({"sources": sources, "seed": cfg.seed, "keys": keys,
                        "min_raters": min_raters, "disagreement_range": disagreement_range})
    blinded, private, template = [], [], []
    for row, key in zip(rows, keys):
        view = views.get(key["pair_id"])
        if view is None:
            raise ValueError("review requires the exact failure observations for every sampled item")
        observations = dict(view)
        observations.pop("pair_id", None)
        # Reuse the predictor's recursive input-leakage guard for failure views.
        from telemetry_reasoning.models.rule_based import _find_forbidden
        if list(_find_forbidden(observations)):
            raise ValueError("review observations contain hidden labels or paired success")
        item = {name: row[name] for name in ("item_id", "task", "reference_failure_mode",
                "reference_failed_subtask", "status", "predicted_failure_mode", "predicted_subtask", "explanation")}
        item.update(evidence=loads(row["evidence"]), observations=observations)
        if model_prompts is not None:
            prompt = model_prompts[key["pair_id"]]
            from telemetry_reasoning.models.prompts import Prompt
            if not isinstance(prompt, Prompt) or prompt.payload.get('task') != row['task']:
                raise ValueError('review context requires the task-matching exact inference Prompt')
            item.update(model_input_messages=prompt.messages, prompt_sha256=prompt.prompt_sha256)
        item["item_sha256"] = digest(item)
        blinded.append(item)
        record = indexed.by_key[key["pair_id"], key["model_variant"]]
        private.append({**key, "item_sha256": item["item_sha256"],
                        "record_sha256": digest(record.model_dump(mode="json")), "run_sha256": run_hash})
        template.append({"packet_id": packet_id, "item_id": item["item_id"],
                         "item_sha256": item["item_sha256"], "annotation_id": "", "reviewer_id": "",
                         "reviewed_at": "", "scores": {name: None for name in SCORES},
                         "not_applicable": {}, "notes": ""})
    manifest = {"schema_version": 1, "kind": "explanation_review", "packet_id": packet_id,
                "sources": sources, "n_items": len(blinded), "min_raters": min_raters,
                "disagreement_range": disagreement_range, "sampling": cfg.model_dump(mode="json"),
                "review_status": "awaiting_human_review", "score_direction": "5 is best for every score",
                "reference_labels": "dataset_mode_and_subtask_v1",
                "exact_model_input_context": model_prompts is not None,
                "rubric": {"factual_consistency": "Claims agree with the supplied observations.",
                           "unsupported_claims": "No unsupported success, failure or causal claims.",
                           "evidence_support": "Citations support the explanation; NA if no citations.",
                           "abstention_appropriateness": "Uncertainty is appropriate; NA for ok.",
                           "causal_support": "Evidence supports the causal diagnosis; NA for abstain.",
                           "clarity_completeness": "Clear, concise, complete rationale and limitations."},
                "private_files": ["private_key.jsonl"], "reviewer_files": ["blinded.jsonl", "ratings_template.jsonl"]}
    return publish_packet(output_dir, manifest, {"blinded.jsonl": blinded, "private_key.jsonl": private,
                                                "ratings_template.jsonl": template})


class Rating(BaseModel):
    model_config = ConfigDict(extra="forbid")
    packet_id: str
    item_id: str
    item_sha256: str
    annotation_id: str
    reviewer_id: str
    reviewed_at: str
    scores: dict[str, int | None]
    not_applicable: dict[str, str] = Field(default_factory=dict)
    notes: str = ""

    @field_validator("annotation_id", "reviewer_id")
    @classmethod
    def _named(cls, value: str) -> str:
        return require_text(value, "annotation/reviewer identity")

    @field_validator("reviewed_at")
    @classmethod
    def _time(cls, value: str) -> str:
        return require_review_time(value)

    @field_validator("scores", mode="before")
    @classmethod
    def _scores(cls, value: Any) -> Any:
        if not isinstance(value, dict) or set(value) != set(SCORES):
            raise ValueError("all rubric score keys are required")
        if any(v is not None and (type(v) is not int or v not in range(1, 6)) for v in value.values()):
            raise ValueError("scores must be integer 1..5 or null with a not-applicable reason")
        return value


def import_explanation_ratings(
    packet_dir: str | Path, ratings_paths: Sequence[str | Path], *,
    adjudications_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate actual submitted decisions; missing work remains explicit.

    Adjudications are separate named, timestamped Rating objects with an
    additional ``annotation_ids`` list identifying every disputed source rating.
    They never overwrite the independently supplied ratings.
    """
    root = Path(packet_dir)
    manifest = verify_packet(root, "explanation_review")
    rating_sources = [fingerprint(path) for path in ratings_paths]
    adjudication_source = fingerprint(adjudications_path) if adjudications_path is not None else None
    items = {row["item_id"]: row for row in read_jsonl(root / "blinded.jsonl")}
    ratings: dict[str, list[Rating]] = {key: [] for key in items}
    annotations, pairs = set(), set()

    def validate(raw: dict[str, Any]) -> Rating:
        rating = Rating.model_validate(raw)
        if rating.packet_id != manifest["packet_id"] or rating.item_id not in items:
            raise ValueError("rating refers to another packet or unknown item")
        item = items[rating.item_id]
        if rating.item_sha256 != item["item_sha256"]:
            raise ValueError("rating item hash is stale")
        expected_na = {"causal_support"} if item["status"] == "abstain" else {"abstention_appropriateness"}
        if not item["evidence"]:
            expected_na.add("evidence_support")
        if set(rating.not_applicable) != expected_na or any(not reason.strip() for reason in rating.not_applicable.values()):
            raise ValueError("not-applicable reasons must match status and citation availability")
        if {name for name, score in rating.scores.items() if score is None} != expected_na:
            raise ValueError("every applicable rubric score must be completed")
        if rating.annotation_id in annotations:
            raise ValueError("duplicate annotation_id")
        annotations.add(rating.annotation_id)
        return rating

    for path in ratings_paths:
        for raw in read_jsonl(path):
            rating = validate(raw)
            key = (rating.item_id, rating.reviewer_id)
            if key in pairs:
                raise ValueError("duplicate reviewer rating for an item")
            pairs.add(key)
            ratings[rating.item_id].append(rating)
    disputed = []
    for key, values in ratings.items():
        if any(len(scores := [r.scores[name] for r in values if r.scores[name] is not None]) > 1
               and max(scores) - min(scores) >= manifest["disagreement_range"] for name in SCORES):
            disputed.append(key)
    adjudications: dict[str, Rating] = {}
    if adjudications_path is not None:
        for raw in read_jsonl(adjudications_path):
            source_ids = raw.pop("annotation_ids", None)
            rating = validate(raw)
            if rating.item_id not in disputed or rating.item_id in adjudications:
                raise ValueError("adjudication requires one disputed item")
            if (not isinstance(source_ids, list) or len(source_ids) != len(set(source_ids))
                    or set(source_ids) != {r.annotation_id for r in ratings[rating.item_id]}):
                raise ValueError("adjudication must bind every independent rating annotation")
            if not rating.notes.strip():
                raise ValueError("adjudication requires a rationale in notes")
            adjudications[rating.item_id] = rating
    missing = [key for key, values in ratings.items() if len(values) < manifest["min_raters"]]
    unresolved = [key for key in disputed if key not in adjudications]
    aggregates = {}
    for name in SCORES:
        values = [r.scores[name] for group in ratings.values() for r in group if r.scores[name] is not None]
        aggregates[name] = {"n_ratings": len(values), "mean": statistics.fmean(values) if values else None,
                            "n_not_applicable": sum(r.scores[name] is None for group in ratings.values() for r in group)}
    check_sources([*manifest["sources"], *rating_sources, *([adjudication_source] if adjudication_source else [])])
    return {"schema_version": 1, "packet_id": manifest["packet_id"],
            "packet_manifest_sha256": fingerprint(root / "packet_manifest.json")["sha256"],
            "review_verification": "named reviewer assertions; identity and quality not independently certified",
            "explanation_review_complete": bool(items) and not missing and not unresolved,
            "n_items": len(items), "n_ratings": sum(map(len, ratings.values())),
            "n_reviewers": len({r.reviewer_id for group in ratings.values() for r in group}),
            "rater_counts": {key: len(values) for key, values in ratings.items()},
            "missing_items": missing, "disputed_items": disputed, "unresolved_disputes": unresolved,
            "adjudications": [r.model_dump(mode="json") for r in adjudications.values()],
            "aggregates": aggregates,
            "ratings": [r.model_dump(mode="json") for group in ratings.values() for r in group],
            "rating_sources": rating_sources,
            "adjudication_source": adjudication_source}
