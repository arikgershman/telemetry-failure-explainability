"""Source-bound prospective train/dev preference packets and human-decision import.

Candidates can be actual HF completions or explicitly labelled proposals on real
observations. Neither a proposal nor an exported blank form is a human preference.
Test identities and synthetic source runs are refused before prompt construction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from telemetry_reasoning.eval.contracts import read_predictions
from telemetry_reasoning.eval.review import (
    canonical, check_sources, digest, fingerprint, loads, publish_packet, read_jsonl,
    require_review_time, require_text, verify_packet,
)
from telemetry_reasoning.models.llm import parse_response
from telemetry_reasoning.models.constrained_bytes import validate_completion_text
from telemetry_reasoning.models.prompts import DEFAULT_TEMPLATE_DIR, TEMPLATE_FILENAMES, ModelVariant, build_prompt
from telemetry_reasoning.models.training_data import _bt_path, _split_index, PreferenceRecord
from telemetry_reasoning.schemas import PairedBehaviorTree


def _response(raw: str, prompt: Any, pair_id: str, *, observed_protocol: bool = False) -> str:
    parsed = parse_response(raw, prompt, pair_id, "stub")
    if parsed["status"] == "error":
        raise ValueError("preference candidates must be usable ok/abstain responses")
    controlled = {k: v for k, v in parsed.items() if k not in {"pair_id", "model_variant", "backend"}}
    if observed_protocol:
        wire = json.dumps({name: controlled[name] for name in (
            "predicted_failure_mode", "predicted_subtask", "explanation", "evidence", "status")},
            ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        if validate_completion_text(prompt, wire, max_new_tokens=65536).get("complete") is not True:
            raise ValueError("corrected/candidate response cannot be emitted by observed_json_v2")
    return canonical(controlled)


def _source_candidate(candidate: dict[str, Any], response: str, key: tuple[str, str, str],
                      prompt_hash: str, sources: list[dict[str, Any]]) -> dict[str, Any]:
    source = candidate.get("source")
    if not isinstance(source, dict):
        raise ValueError("every candidate requires explicit model_output or proposed provenance")
    if source.get("kind") == "proposed":
        if set(source) != {"kind", "proposal_id", "rationale"}:
            raise ValueError("proposed candidates require proposal_id/rationale without reviewer claims")
        require_text(source["proposal_id"], "proposal_id")
        require_text(source["rationale"], "proposal rationale")
        return dict(source)
    if source.get("kind") != "model_output" or set(source) != {"kind", "prediction_file", "run_file"}:
        raise ValueError("synthetic/unknown candidate provenance is prohibited")
    prediction, run = fingerprint(source["prediction_file"]), fingerprint(source["run_file"])
    sources.extend([prediction, run])
    run_data = loads(Path(source["run_file"]).read_bytes())
    if run_data.get("backend") != "hf" or run_data.get("synthetic") is not False:
        raise ValueError("preference source run must be real HF output, never synthetic")
    requests = [r for r in run_data.get("requests", [])
                if r.get("pair_id") == key[1] and r.get("model_variant") == key[2]]
    if len(requests) != 1 or requests[0].get("prompt_sha256") != prompt_hash:
        raise ValueError("source run request does not bind the exact current prompt")
    parsed = read_predictions(source["prediction_file"])
    matching = [r for r in parsed.records if r.pair_id == key[1] and r.model_variant == key[2]]
    if len(matching) != 1 or matching[0].backend != "hf":
        raise ValueError("source completion has no unique matching real prediction")
    controlled = {k: v for k, v in matching[0].model_dump(mode="json").items()
                  if k not in {"pair_id", "model_variant", "backend"}}
    if canonical(controlled) != response:
        raise ValueError("candidate differs from its claimed source completion")
    return {"kind": "model_output", "completion": prediction, "run": run,
            "completion_sha256": digest(controlled), "run_sha256": run["sha256"]}


def export_preference_packet(
    bt_dir: str | Path, candidates_path: str | Path, manifest_path: str | Path,
    output_dir: str | Path, *, scope: str, seed: int = 723,
    bt_subdir: str = "enriched-bt", template_dir: str | Path | None = None,
    prompt_serialization: str = "legacy_json_v1", min_raters: int = 1,
    cohort: str | Path | None = None,
    include_reference_labels: bool = False,
    review_mode: str = "comparison",
) -> dict[str, Any]:
    """Export an explicit bounded cohort; selected condition groups stay complete.

    Groups stay complete by default. An explicit source-bound fitting cohort
    may retain fewer pairs within their original groups; report every exclusion
    and require the exact audited main prompt. No pair may change split.
    """
    require_text(scope, "experiment scope")
    if review_mode not in {"comparison", "correction"}:
        raise ValueError("review_mode must be comparison or correction")
    if review_mode == "correction" and prompt_serialization != "telemetry_columnar_v1":
        raise ValueError("correction packets require the columnar observed_json_v2 workflow")
    if type(seed) is not int or seed < 0 or type(min_raters) is not int or min_raters < 1:
        raise ValueError("invalid seed/min_raters")
    root, candidates_path, manifest_path = map(Path, (bt_dir, candidates_path, manifest_path))
    if not root.is_dir() or root.is_symlink():
        raise ValueError("BT root must be a real directory")
    if Path(output_dir).resolve().is_relative_to(root.resolve()):
        raise ValueError("review outputs must be outside the immutable BT input tree")
    subpath = Path(bt_subdir)
    if subpath.is_absolute() or ".." in subpath.parts or "\\" in bt_subdir:
        raise ValueError("unsafe BT subdirectory")
    directory = Path(template_dir) if template_dir is not None else DEFAULT_TEMPLATE_DIR
    sources = [fingerprint(candidates_path), fingerprint(manifest_path), fingerprint(__file__)]
    for filename in TEMPLATE_FILENAMES.values():
        sources.append(fingerprint(directory / filename))
    for name in ("prompts.py", "prompt_serialization.py", "llm.py", "training_data.py"):
        path = Path(__file__).with_name(name)
        if path.exists():
            sources.append(fingerprint(path))
    dataset_manifest = loads(manifest_path.read_bytes())
    if dataset_manifest.get("synthetic") is True or dataset_manifest.get("preference_mode") == "synthetic_demo":
        raise ValueError("synthetic datasets cannot be mixed into a real preference packet")
    index = _split_index(dataset_manifest)
    specs = read_jsonl(candidates_path)
    if not specs:
        raise ValueError("candidate cohort must be nonempty")
    selected: set[tuple[str, str, str]] = set()
    for spec in specs:
        if set(spec) != {"task", "pair_id", "model_variant", "candidates"}:
            raise ValueError("candidate rows require task/pair/variant/candidates only")
        key = spec["task"], spec["pair_id"], ModelVariant(spec["model_variant"]).value
        source = index.get(key[:2])
        if source is None or source["split"] == "test":
            raise ValueError("unknown or held-out test identity is prohibited")
        if key in selected:
            raise ValueError("duplicate candidate identity")
        selected.add(key)
    variants = sorted({key[2] for key in selected})
    groups = {(task, index[task, pair]["initial_condition_id"]) for task, pair, _ in selected}
    expected = {(task, pair, variant) for (task, pair), source in index.items()
                if (task, source["initial_condition_id"]) in groups for variant in variants}
    cohort_rows = None
    cohort_source = None
    if cohort is not None:
        cohort_source = fingerprint(cohort)
        declared = loads(Path(cohort).read_bytes())
        if (not isinstance(declared, dict)
                or type(declared.get("schema_version")) is not int or declared["schema_version"] != 1
                or declared.get("kind") != "prospective_preference_cohort"
                or declared.get("scope") != "fitting_pairs_within_existing_train_dev_groups"
                or declared.get("dataset_manifest_sha256") != fingerprint(manifest_path)["sha256"]
                or declared.get("synthetic") is not False or declared.get("test_data_used") is not False
                or prompt_serialization != "telemetry_columnar_v1" or variants != ["main"]):
            raise ValueError("fitting cohort requires the exact dataset and audited columnar main profile")
        context, reserve = declared.get("context_tokens"), declared.get("reserved_output_tokens")
        if (type(context) is not int or not 0 < context <= 65536
                or type(reserve) is not int or not 0 < reserve < context
                or not isinstance(declared.get("pairs"), list) or not declared["pairs"]):
            raise ValueError("fitting cohort requires explicit pairs and a bounded token budget")
        cohort_rows = {}
        for row in declared["pairs"]:
            key = row["task"], row["pair_id"]
            original = index.get(key)
            if (key in cohort_rows or original is None or row.get("split") not in ("train", "dev")
                    or (row["split"], str(row["initial_condition_id"])) !=
                       (original["split"], original["initial_condition_id"])
                    or type(row.get("input_tokens")) is not int or row["input_tokens"] <= 0
                    or row["input_tokens"] + reserve > context):
                raise ValueError("fitting cohort changes a frozen group/split, duplicates a pair, or exceeds budget")
            cohort_rows[key] = row
        if selected != {(task, pair, "main") for task, pair in cohort_rows}:
            raise ValueError("candidate identities must exactly cover the declared fitting cohort")
        counts_declared = {split: sum(row["split"] == split for row in cohort_rows.values())
                           for split in ("train", "dev")}
        if declared.get("counts") != counts_declared:
            raise ValueError("fitting cohort counts disagree with its explicit pairs")
        sources.append(cohort_source)
    elif selected != expected:
        raise ValueError("selected condition groups must be intact for every intended variant")
    group_coverage = []
    for task, condition in sorted(groups):
        members = {pair for (t, pair), row in index.items()
                   if t == task and row["initial_condition_id"] == condition}
        included = {pair for t, pair, _ in selected if t == task and pair in members}
        group_coverage.append({"task": task, "initial_condition_id": condition,
            "split": index[task, next(iter(members))]["split"], "total_pairs": len(members),
            "selected_pairs": len(included), "complete": included == members,
            "excluded_pair_ids": sorted(members - included)})
    counts = {split: sum(index[task, pair]["split"] == split for task, pair, _ in selected)
              for split in ("train", "dev")}
    if not all(counts.values()):
        raise ValueError("prospective packet requires nonempty train and dev cohorts")
    rng = random.Random(seed)
    specs.sort(key=lambda row: (row["task"], row["pair_id"], row["model_variant"]))
    rng.shuffle(specs)
    blinded, private = [], []
    for number, spec in enumerate(specs, 1):
        task, pair_id, variant = spec["task"], spec["pair_id"], spec["model_variant"]
        source = index[task, pair_id]
        path = _bt_path(root, task, pair_id, bt_subdir)
        bt = fingerprint(path)
        sources.append(bt)
        tree = PairedBehaviorTree.model_validate_json(path.read_bytes())
        if tree.metadata.task.value != task or tree.metadata.pair_id != pair_id:
            raise ValueError("BT identity differs from manifest")
        if any(f"{task}/{getattr(tree.metadata, kind + '_file')}" != source[kind + "_file"]
               for kind in ("success", "failure")):
            raise ValueError("BT source files differ from manifest")
        if tree.metadata.failure_mode.value != source["failure_mode"]:
            raise ValueError("BT storage metadata differs from manifest")
        prompt = build_prompt(tree, variant, template_dir=directory, serialization=prompt_serialization)
        if cohort_rows is not None and cohort_rows[task, pair_id].get("prompt_sha256") != prompt.prompt_sha256:
            raise ValueError("fitting cohort audited prompt hash differs from the exact review prompt")
        candidates = spec["candidates"]
        if not isinstance(candidates, list) or (len(candidates) != 1 if review_mode == "correction" else len(candidates) < 2):
            raise ValueError("correction requires one actual candidate; comparison requires at least two structured candidates")
        proposals = []
        for candidate in candidates:
            if not isinstance(candidate, dict) or set(candidate) != {"response", "source"}:
                raise ValueError("candidate requires response and source")
            if review_mode == "correction" and candidate.get("source", {}).get("kind") != "model_output":
                raise ValueError("correction packets require a genuine model_output source")
            response = _response(candidate["response"], prompt, pair_id, observed_protocol=review_mode == "correction")
            provenance = _source_candidate(candidate, response, (task, pair_id, variant), prompt.prompt_sha256, sources)
            proposals.append((response, provenance))
        if len({response for response, _ in proposals}) != len(proposals):
            raise ValueError("candidates must differ semantically")
        rng.shuffle(proposals)
        item = {"item_id": f"P{number:04d}", "task": task, "messages": prompt.messages,
                "review_mode": review_mode,
                "prompt_sha256": prompt.prompt_sha256, "bt_sha256": bt["sha256"],
                "candidates": [{"candidate_id": f"C{i + 1}", "response": loads(value)}
                               for i, (value, _) in enumerate(proposals)]}
        if include_reference_labels:
            item.update(reference_failure_mode=tree.metadata.failure_mode.value,
                        reference_failed_subtask=tree.metadata.failed_subtask.value)
        item["item_sha256"] = digest(item)
        blinded.append(item)
        private.append({"item_id": item["item_id"], "item_sha256": item["item_sha256"],
                        "task": task, "pair_id": pair_id, "model_variant": variant,
                        "split": source["split"], "initial_condition_id": source["initial_condition_id"],
                        "bt": bt, "prompt_sha256": prompt.prompt_sha256,
                        "candidates": {f"C{i + 1}": provenance for i, (_, provenance) in enumerate(proposals)}})
    sources = list({entry["path"]: entry for entry in sources}.values())
    packet_id = digest({"sources": sources, "items": private, "scope": scope, "seed": seed})
    template = [{"packet_id": packet_id, "item_id": item["item_id"], "item_sha256": item["item_sha256"],
                 "bt_sha256": item["bt_sha256"], "prompt_sha256": item["prompt_sha256"],
                 "annotation_id": "", "reviewer_id": "", "reviewed_at": "", "decision": "",
                 "chosen_candidate_id": None, "rejected_candidate_id": None,
                 "chosen_response": None, "rejected_response": None, "rationale": ""} for item in blinded]
    manifest = {"schema_version": 1, "kind": "preference_review", "packet_id": packet_id,
                "review_mode": review_mode,
                "sources": sources, "bt_dir": str(root.resolve()), "manifest_path": str(manifest_path.resolve()),
                "manifest_sha256": fingerprint(manifest_path)["sha256"], "bt_subdir": bt_subdir,
                "template_dir": str(directory.resolve()), "prompt_serialization": prompt_serialization,
                "scope": scope, "seed": seed, "variants": variants, "rows": counts,
                "n_items": len(blinded), "min_raters": min_raters, "split_unit": "(task, initial_condition_id)",
                "cohort_counts": {"tasks": {task: sum(key[0] == task for key in selected)
                                            for task in sorted({key[0] for key in selected})},
                                  "failure_modes": {mode: sum(index[key[:2]]["failure_mode"] == mode for key in selected)
                                                    for mode in sorted({index[key[:2]]["failure_mode"] for key in selected})},
                                  "condition_groups": len(groups)},
                "group_coverage": group_coverage,
                **({"fitting_cohort": cohort_source} if cohort_source is not None else {}),
                "review_status": "awaiting_human_decisions", "excluded_splits": ["test"],
                "reference_labels": "dataset_mode_and_subtask_v1" if include_reference_labels else "not_supplied",
                "private_files": ["private_key.jsonl"], "reviewer_files": ["blinded.jsonl", "decisions_template.jsonl"]}
    return publish_packet(output_dir, manifest, {"blinded.jsonl": blinded, "private_key.jsonl": private,
                                                "decisions_template.jsonl": template})


class PreferenceDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    packet_id: str
    item_id: str
    item_sha256: str
    bt_sha256: str
    prompt_sha256: str
    annotation_id: str
    reviewer_id: str
    reviewed_at: str
    decision: str
    chosen_candidate_id: str | None = None
    rejected_candidate_id: str | None = None
    chosen_response: dict[str, Any] | None = None
    rejected_response: dict[str, Any] | None = None
    rationale: str

    @field_validator("annotation_id", "reviewer_id", "rationale")
    @classmethod
    def _nonempty(cls, value: str) -> str:
        return require_text(value, "annotation identity/rationale")

    @field_validator("reviewed_at")
    @classmethod
    def _time(cls, value: str) -> str:
        return require_review_time(value)

    @model_validator(mode="after")
    def _decision(self) -> "PreferenceDecision":
        if self.decision not in {"prefer", "tie", "skip", "disputed"}:
            raise ValueError("decision must be prefer/tie/skip/disputed")
        if self.decision == "prefer":
            for label in ("chosen", "rejected"):
                if (getattr(self, label + "_candidate_id") is None) == (getattr(self, label + "_response") is None):
                    raise ValueError("each choice requires exactly one candidate ID or corrected structured response")
        elif any(getattr(self, field) is not None for field in ("chosen_candidate_id", "rejected_candidate_id",
                                                               "chosen_response", "rejected_response")):
            raise ValueError("tie/skip/disputed decisions cannot assert an ordering")
        return self


def import_preference_decisions(packet_dir: str | Path, decisions_paths: list[str | Path],
                                output_dir: str | Path) -> dict[str, Any]:
    root = Path(packet_dir)
    manifest = verify_packet(root, "preference_review")
    decision_sources = [fingerprint(path) for path in decisions_paths]
    items = {row["item_id"]: row for row in read_jsonl(root / "blinded.jsonl")}
    private = {row["item_id"]: row for row in read_jsonl(root / "private_key.jsonl")}
    index = _split_index(loads(Path(manifest["manifest_path"]).read_bytes()))
    grouped: dict[str, list[tuple[PreferenceDecision, str | None, str | None]]] = {key: [] for key in items}
    annotation_ids, reviewer_items = set(), set()
    for path in decisions_paths:
        for raw in read_jsonl(path):
            decision = PreferenceDecision.model_validate(raw)
            if decision.packet_id != manifest["packet_id"] or decision.item_id not in items:
                raise ValueError("decision refers to another packet or unknown item")
            item, key = items[decision.item_id], private[decision.item_id]
            if any(getattr(decision, field) != item[field] for field in ("item_sha256", "bt_sha256", "prompt_sha256")):
                raise ValueError("decision BT/prompt/item hashes are stale")
            if decision.annotation_id in annotation_ids or (decision.item_id, decision.reviewer_id) in reviewer_items:
                raise ValueError("duplicate annotation or reviewer/item decision")
            annotation_ids.add(decision.annotation_id)
            reviewer_items.add((decision.item_id, decision.reviewer_id))
            source = index[key["task"], key["pair_id"]]
            if source["split"] != key["split"] or source["initial_condition_id"] != key["initial_condition_id"]:
                raise ValueError("reviewed group/split changed")
            tree = PairedBehaviorTree.model_validate_json(Path(key["bt"]["path"]).read_bytes())
            prompt = build_prompt(tree, key["model_variant"], template_dir=manifest["template_dir"],
                                  serialization=manifest["prompt_serialization"])
            if prompt.prompt_sha256 != key["prompt_sha256"] or prompt.messages != item["messages"]:
                raise ValueError("reviewed prompt changed")
            choices = []
            for label in ("chosen", "rejected"):
                if decision.decision != "prefer":
                    choices.append(None)
                    continue
                candidate_id = getattr(decision, label + "_candidate_id")
                if candidate_id is not None:
                    matching = [candidate["response"] for candidate in item["candidates"]
                                if candidate["candidate_id"] == candidate_id]
                    if len(matching) != 1:
                        raise ValueError("unknown candidate ID")
                    value = matching[0]
                else:
                    value = getattr(decision, label + "_response")
                choices.append(_response(canonical(value), prompt, key["pair_id"],
                                         observed_protocol=manifest.get("review_mode") == "correction"))
            if decision.decision == "prefer" and choices[0] == choices[1]:
                raise ValueError("chosen/rejected must differ semantically")
            grouped[decision.item_id].append((decision, *choices))
    reviewed, missing, disputed, nonordered = [], [], [], []
    packet_hash = fingerprint(root / "packet_manifest.json")["sha256"]
    for item_id, group in grouped.items():
        if len(group) < manifest["min_raters"]:
            missing.append(item_id)
            continue
        if any(row[0].decision == "disputed" for row in group) or len({(row[0].decision, row[1], row[2]) for row in group}) > 1:
            disputed.append(item_id)
            continue
        decision, chosen, rejected = group[0]
        if decision.decision != "prefer":
            nonordered.append(item_id)
            continue
        key = private[item_id]
        provenance = {"kind": "human_reviewed", "annotation_id": decision.annotation_id,
                      "reviewer_id": decision.reviewer_id, "reviewed_at": decision.reviewed_at,
                      "rationale": decision.rationale, "bt_sha256": decision.bt_sha256,
                      "prompt_sha256": decision.prompt_sha256, "packet_id": manifest["packet_id"],
                      "packet_item_id": item_id, "packet_manifest_sha256": packet_hash,
                      "manifest_sha256": manifest["manifest_sha256"], "split": key["split"],
                      "initial_condition_id": key["initial_condition_id"],
                      "review_annotation_ids": [row[0].annotation_id for row in group],
                      "candidate_sources_sha256": digest(key["candidates"]),
                      "packet_review_complete": False}
        reviewed.append(PreferenceRecord.model_validate({"task": key["task"], "pair_id": key["pair_id"],
                        "model_variant": key["model_variant"], "chosen": chosen, "rejected": rejected,
                        "preference_provenance": provenance}).model_dump(mode="json", exclude_none=True))
    counts = {variant: {split: sum(row["model_variant"] == variant and row["preference_provenance"]["split"] == split
                                  for row in reviewed) for split in ("train", "dev")} for variant in manifest["variants"]}
    qualified = bool(counts) and all(all(values.values()) for values in counts.values())
    complete = qualified and not missing and not disputed
    for row in reviewed:
        row["preference_provenance"]["packet_review_complete"] = complete
    report = {"schema_version": 1, "kind": "preference_decisions", "packet_id": manifest["packet_id"],
              "packet_manifest_sha256": packet_hash, "sources": [fingerprint(root / "packet_manifest.json"),
              *manifest["sources"], *decision_sources],
              "training_acceptance": "reviewed_annotations_supplied" if complete
                                     else "incomplete_review_not_qualified",
              "review_verification": "named reviewer assertions; identity and quality not independently certified",
              "rows_by_variant": counts, "missing_items": missing, "disputed_items": disputed,
              "nonordered_items": nonordered, "n_decisions": sum(map(len, grouped.values())),
              "n_reviewers": len({row[0].reviewer_id for group in grouped.values() for row in group})}
    # Partial decisions remain inspectable, but cannot masquerade as a usable
    # reviewed.jsonl export. Unresolved items require actual further review.
    artifacts = {"decisions.jsonl": [row[0].model_dump(mode="json") for group in grouped.values() for row in group],
                 "accepted_preferences.jsonl": reviewed}
    if report["training_acceptance"] == "reviewed_annotations_supplied":
        artifacts["reviewed.jsonl"] = reviewed
    return publish_packet(output_dir, report, artifacts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    for name in ("bt-dir", "candidates", "manifest", "output-dir"):
        export.add_argument("--" + name, type=Path, required=True)
    export.add_argument("--scope", required=True)
    export.add_argument("--seed", type=int, default=723)
    export.add_argument("--min-raters", type=int, default=1)
    export.add_argument("--review-mode", choices=("comparison", "correction"), default="comparison",
                        help="correction starts with one actual model response and no proposed preference")
    export.add_argument("--include-reference-labels", action="store_true",
                        help="show dataset mode/subtask labels to reviewers only; inference messages stay unchanged")
    export.add_argument("--bt-subdir", default="enriched-bt")
    export.add_argument("--template-dir", type=Path)
    export.add_argument("--cohort", type=Path, help="explicit source-bound fitting main pairs within original train/dev groups")
    export.add_argument("--prompt-serialization", default="legacy_json_v1",
                        choices=("legacy_json_v1", "telemetry_columnar_v1"))
    imported = commands.add_parser("import")
    imported.add_argument("--packet", type=Path, required=True)
    imported.add_argument("--decisions", type=Path, nargs="+", required=True)
    imported.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            result = export_preference_packet(args.bt_dir, args.candidates, args.manifest, args.output_dir,
                scope=args.scope, seed=args.seed, min_raters=args.min_raters, bt_subdir=args.bt_subdir,
                template_dir=args.template_dir, prompt_serialization=args.prompt_serialization, cohort=args.cohort,
                include_reference_labels=args.include_reference_labels, review_mode=args.review_mode)
        else:
            result = import_preference_decisions(args.packet, args.decisions, args.output_dir)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"preference-review error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({key: result[key] for key in ("packet_id", "review_status", "training_acceptance") if key in result}))
    return 0
