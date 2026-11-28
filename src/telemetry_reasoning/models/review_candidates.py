"""Prepare audited candidates for genuine preference review, without labels.

The second candidate is a declared conservative proposal, never a preferred or
rejected response. It reports previously uncited retained observations and
abstains from causal attribution. A reviewer may prefer the model response,
correct either response, tie, or skip. Two abstentions are an evidence-summary
comparison; they do not constitute two competing causal diagnoses.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any

from telemetry_reasoning.eval.contracts import read_predictions
from telemetry_reasoning.eval.review import canonical, digest, fingerprint, loads, publish_packet, read_jsonl
from telemetry_reasoning.models.llm import parse_response
from telemetry_reasoning.models.constrained_bytes import validate_completion_text
from telemetry_reasoning.models.prompts import build_prompt, DEFAULT_TEMPLATE_DIR, Prompt, TEMPLATE_FILENAMES
from telemetry_reasoning.models.training_data import _bt_path, _split_index
from telemetry_reasoning.schemas import PairedBehaviorTree


POLICY_ID = "observed_uncertainty_proposal_v2"
POLICY = {
    "policy_id": POLICY_ID,
    "candidate_1": "Exact independently parsed actual HF response on the audited main prompt.",
    "candidate_2": "Proposed conservative abstention reporting one or two previously uncited exact failure observations literally in its explanation; structured evidence stays empty under the unchanged observed_json_v2 abstention protocol.",
    "selection": "Prefer final observed stage endpoints, then earlier retained rows; feature order obj_pos, gripper_state, contact_force, gripper_force, ee_pos.",
    "label_access": "Candidate construction uses prompt-visible failure_samples and actual response citations only; no storage labels, injected settings, target poses, or test prompts.",
    "grounding": "Private audit records retain each literal observation and its complete exact source failure row. These are grounding records, not structured abstention citations.",
    "limitations": [
        "The proposal may abstain unnecessarily; its conservatism is not evidence of correctness.",
        "Actual abstention versus proposed abstention compares concrete observations and explanation support, not alternative causal diagnoses.",
        "The fixed proposal style can reveal stylistic cues despite randomized candidate order.",
        "A reviewer must assess the entire visible prompt, and may correct, tie, skip, or dispute both candidates.",
        "These candidates supply no human decisions, preference ordering, training labels, or training qualification.",
    ],
}


def _controlled(value: dict[str, Any]) -> dict[str, Any]:
    return {key: item for key, item in value.items() if key not in {"pair_id", "model_variant", "backend"}}


def _grounded_uncertainty_proposal(prompt: Prompt, actual_response: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Make a literal observation summary with at least one new observation.

    This function deliberately accepts no dataset manifest or stored BT metadata.
    Exact values and original timestamps are copied, never rounded or inferred.
    """
    if actual_response.get("status") not in ("ok", "abstain"):
        raise ValueError("actual response must be usable ok/abstain output")
    already = {canonical(item) for item in actual_response["evidence"]}
    stages = [node["failure_samples"] for node in prompt.payload["subtasks"] if node["failure_samples"]]
    if not stages:
        raise ValueError("a conservative proposal requires retained failure observations")
    final = sorted(stages[-1], key=lambda row: row["timestamp"])
    priority = [final[-1], final[0], *reversed([row for stage in stages for row in stage])]
    selected: list[dict[str, Any]] = []
    for feature in ("obj_pos", "gripper_state", "contact_force", "gripper_force", "ee_pos"):
        for row in priority:
            item = {"subtask": row["subtask"], "timestamp": row["timestamp"],
                    "feature": feature, "value": row[feature]}
            if (canonical(item) in already or item in selected
                    or any((item["subtask"], item["timestamp"]) == (old["subtask"], old["timestamp"])
                           for old in selected)):
                continue
            selected.append(item)
            if len(selected) == 2:
                break
        if len(selected) == 2:
            break
    if not selected:
        raise ValueError("no previously uncited observation remains; do not manufacture a paraphrase")
    observations = "; ".join(
        f"{item['subtask']} t={canonical(item['timestamp'])}: {item['feature']}={canonical(item['value'])}"
        for item in selected)
    explanation = observations + ". These retained observations alone do not verify an initiating failure mode. I abstain from assigning a cause."
    if len(canonical(explanation).encode("utf-8")) - 2 > 512:
        # The fixed bounded observation report must fit the shared v2 wire cap.
        selected = selected[:1]
        item = selected[0]
        explanation = (f"{item['subtask']} t={canonical(item['timestamp'])}: "
                       f"{item['feature']}={canonical(item['value'])}. "
                       "This retained observation alone does not verify an initiating failure mode. I abstain from assigning a cause.")
    response = {"predicted_failure_mode": None, "predicted_subtask": None,
                "explanation": explanation, "evidence": [], "status": "abstain"}
    if len(canonical(explanation).encode("utf-8")) - 2 > 512:
        raise ValueError("proposed explanation exceeds the unchanged protocol wire cap")
    # Independent structured/citation validation is required even for proposals.
    parsed = _controlled(parse_response(canonical(response), prompt, "candidate-validation", "stub"))
    wire = json.dumps({name: parsed[name] for name in (
        "predicted_failure_mode", "predicted_subtask", "explanation", "evidence", "status")},
        ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if validate_completion_text(prompt, wire, max_new_tokens=65536).get("complete") is not True:
        raise ValueError("proposed response cannot be emitted by the unchanged observed_json_v2 protocol")
    if canonical(parsed) == canonical(_controlled(actual_response)):
        raise ValueError("proposal duplicates the actual response")
    grounding = []
    for observation in selected:
        matching = [row for stage in stages for row in stage
                    if (row["subtask"], row["timestamp"]) == (observation["subtask"], observation["timestamp"])]
        if len(matching) != 1 or matching[0][observation["feature"]] != observation["value"]:
            raise ValueError("literal proposal observation does not have one exact source failure row")
        grounding.append({"observation": observation, "source_row": dict(matching[0])})
    return parsed, grounding


def uncertainty_proposal(prompt: Prompt, actual_response: dict[str, Any]) -> dict[str, Any]:
    """Return the protocol-compatible proposal; private grounding stays separate."""
    return _grounded_uncertainty_proposal(prompt, actual_response)[0]


def prepare_candidates(source_index: str | Path, cohort: str | Path, manifest: str | Path,
                       bt_dir: str | Path, output_dir: str | Path, *,
                       bt_subdir: str = "enriched-bt", template_dir: str | Path | None = None,
                       review_mode: str = "comparison") -> dict[str, Any]:
    """Audit complete real source records and atomically publish unordered pairs."""
    source_index, cohort, manifest, root = map(Path, (source_index, cohort, manifest, bt_dir))
    if review_mode not in {"comparison", "correction"}:
        raise ValueError("review_mode must be comparison or correction")
    if root.is_symlink() or not root.is_dir() or Path(output_dir).resolve().is_relative_to(root.resolve()):
        raise ValueError("use a real BT directory and a fresh output outside its input tree")
    subpath = Path(bt_subdir)
    if subpath.is_absolute() or ".." in subpath.parts or "\\" in bt_subdir:
        raise ValueError("unsafe BT subdirectory")
    directory = DEFAULT_TEMPLATE_DIR if template_dir is None else Path(template_dir)
    sources = [fingerprint(path) for path in (source_index, cohort, manifest, Path(__file__))]
    for filename in TEMPLATE_FILENAMES.values():
        sources.append(fingerprint(directory / filename))
    for filename in ("prompts.py", "prompt_serialization.py", "llm.py", "training_data.py"):
        sources.append(fingerprint(Path(__file__).with_name(filename)))
    index_data, declared, dataset = (loads(path.read_bytes()) for path in (source_index, cohort, manifest))
    cohort_source = fingerprint(cohort)
    if (index_data.get("status") != "verified_actual_model_candidate_sources"
            or index_data.get("source_cohort") != {key: cohort_source[key] for key in ("sha256", "size_bytes")}):
        raise ValueError("candidate source index must bind the exact declared fitting cohort")
    if (declared.get("schema_version") != 1 or declared.get("kind") != "prospective_preference_cohort"
            or declared.get("scope") != "fitting_pairs_within_existing_train_dev_groups"
            or declared.get("dataset_manifest_sha256") != fingerprint(manifest)["sha256"]
            or declared.get("synthetic") is not False or declared.get("test_data_used") is not False
            or dataset.get("synthetic") is True):
        raise ValueError("an exact real train/dev cohort and dataset manifest are required")
    index = _split_index(dataset)
    context, reserve = declared.get("context_tokens"), declared.get("reserved_output_tokens")
    if (type(context) is not int or not 0 < context <= 65536
            or type(reserve) is not int or not 0 < reserve < context):
        raise ValueError("cohort requires the audited bounded context/output budget")
    cohort_rows: dict[tuple[str, str], dict[str, Any]] = {}
    for row in declared["pairs"]:
        key = row["task"], row["pair_id"]
        original = index.get(key)
        if (key in cohort_rows or original is None or row.get("split") not in ("train", "dev")
                or (row["split"], str(row["initial_condition_id"])) !=
                   (original["split"], original["initial_condition_id"])):
            raise ValueError("cohort changes a group/split or contains an unknown/test identity")
        if (type(row.get("input_tokens")) is not int or row["input_tokens"] <= 0
                or row["input_tokens"] + reserve > context):
            raise ValueError("cohort request exceeds its unchanged context budget")
        cohort_rows[key] = row
    records = index_data.get("records", [])
    record_keys = [(row["task"], row["pair_id"]) for row in records]
    if (not records or len(set(record_keys)) != len(records) or set(record_keys) != set(cohort_rows)
            or index_data.get("count") != len(records)):
        raise ValueError("actual candidate records must uniquely cover every declared fitting pair")
    counts = dict(Counter(row["split"] for row in cohort_rows.values()))
    if set(counts) != {"train", "dev"} or counts != declared.get("counts") or counts != index_data.get("counts_by_split"):
        raise ValueError("candidate and cohort train/dev counts disagree")
    candidates, audit = [], []
    prediction_cache: dict[str, Any] = {}
    run_cache: dict[str, Any] = {}
    raw_cache: dict[str, Any] = {}
    for record in sorted(records, key=lambda row: (row["task"], row["pair_id"])):
        task, pair_id = key = record["task"], record["pair_id"]
        frozen = cohort_rows[key]
        if (record.get("split"), str(record.get("initial_condition_id"))) != (frozen["split"], str(frozen["initial_condition_id"])):
            raise ValueError("source index changes the frozen split or condition group")
        bt_path = _bt_path(root, task, pair_id, bt_subdir)
        bt = fingerprint(bt_path)
        sources.append(bt)
        tree = PairedBehaviorTree.model_validate_json(bt_path.read_bytes())
        original = index[key]
        if ((tree.metadata.task.value, tree.metadata.pair_id) != key
                or any(f"{task}/{getattr(tree.metadata, kind + '_file')}" != original[kind + "_file"]
                       for kind in ("success", "failure"))):
            raise ValueError("BT source identity differs from the frozen dataset manifest")
        prompt = build_prompt(tree, "main", template_dir=directory, serialization="telemetry_columnar_v1")
        if record.get("prompt_sha256") != prompt.prompt_sha256 or frozen.get("prompt_sha256") != prompt.prompt_sha256:
            raise ValueError("actual candidate does not bind the exact audited main prompt")
        pred_path, run_path = Path(record["prediction_file"]), Path(record["run_file"])
        raw_path = run_path.parent / "completions.jsonl"
        for path in (pred_path, run_path, raw_path):
            sources.append(fingerprint(path))
        if str(pred_path) not in prediction_cache:
            prediction_cache[str(pred_path)] = read_predictions(pred_path)
        if str(run_path) not in run_cache:
            run_cache[str(run_path)] = loads(run_path.read_bytes())
        if str(raw_path) not in raw_cache:
            raw_cache[str(raw_path)] = read_jsonl(raw_path)
        run = run_cache[str(run_path)]
        predictions = [item.model_dump(mode="json") for item in prediction_cache[str(pred_path)].records
                       if item.pair_id == pair_id and item.model_variant == "main"]
        requests = [item for item in run.get("requests", []) if item.get("pair_id") == pair_id and item.get("model_variant") == "main"]
        completions = [item for item in raw_cache[str(raw_path)] if item.get("pair_id") == pair_id and item.get("model_variant") == "main"]
        if (run.get("backend") != "hf" or run.get("synthetic") is not False
                or len(predictions) != 1 or len(requests) != 1 or len(completions) != 1
                or predictions[0].get("backend") != "hf"):
            raise ValueError("candidate requires a unique actual HF request, raw completion, and prediction")
        request, completion = requests[0], completions[0]
        actual = _controlled(predictions[0])
        raw = completion.get("text")
        if not isinstance(raw, str):
            raise ValueError("actual source completion must retain its raw text")
        raw_sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        if (any(item.get("completion_sha256") != raw_sha for item in (record, request, completion))
                or any(item.get("prompt_sha256") != prompt.prompt_sha256 for item in (request, completion))
                or completion.get("backend") != "hf" or completion.get("messages") != prompt.messages
                or any(item.get("status") not in ("ok", "abstain") for item in (record, request, completion, actual))
                or request.get("status") != actual["status"] or record.get("status") != actual["status"]
                or canonical(_controlled(parse_response(raw, prompt, pair_id, "hf"))) != canonical(actual)):
            raise ValueError("candidate raw text, exact prompt, status, and prediction provenance disagree")
        actual_candidate = {"response": canonical(actual), "source": {"kind": "model_output",
            "prediction_file": str(pred_path.resolve()), "run_file": str(run_path.resolve())}}
        if review_mode == "correction":
            wire = json.dumps({name: actual[name] for name in (
                "predicted_failure_mode", "predicted_subtask", "explanation", "evidence", "status")},
                ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            if validate_completion_text(prompt, wire, max_new_tokens=65536).get("complete") is not True:
                raise ValueError("actual correction source violates observed_json_v2")
            candidates.append({"task": task, "pair_id": pair_id, "model_variant": "main",
                               "candidates": [actual_candidate]})
            audit.append({"task": task, "pair_id": pair_id, "split": frozen["split"],
                "initial_condition_id": frozen["initial_condition_id"], "bt_sha256": bt["sha256"],
                "prompt_sha256": prompt.prompt_sha256, "raw_completion_sha256": raw_sha,
                "actual_response_sha256": digest(actual), "actual_status": actual["status"],
                "contrast": "actual_response_awaiting_human_correction", "human_decisions": 0})
            continue
        proposal, grounding = _grounded_uncertainty_proposal(prompt, actual)
        proposal_id = digest({"policy": POLICY_ID, "prompt_sha256": prompt.prompt_sha256, "response": proposal})
        candidates.append({"task": task, "pair_id": pair_id, "model_variant": "main", "candidates": [
            actual_candidate,
            {"response": canonical(proposal), "source": {"kind": "proposed", "proposal_id": proposal_id,
                "rationale": "Deterministic " + POLICY_ID + " proposal using only exact prompt-visible failure observations. May abstain unnecessarily; no preference or human review is asserted."}},
        ]})
        audit.append({"task": task, "pair_id": pair_id, "split": frozen["split"],
            "initial_condition_id": frozen["initial_condition_id"], "bt_sha256": bt["sha256"],
            "prompt_sha256": prompt.prompt_sha256, "raw_completion_sha256": raw_sha,
            "actual_response_sha256": digest(actual), "proposal_response_sha256": digest(proposal),
            "proposal_id": proposal_id, "actual_status": actual["status"],
            "contrast": "diagnosis_vs_conservative_uncertainty" if actual["status"] == "ok" else "abstention_evidence_summary",
            "novel_exact_observations": len(grounding), "grounding_records": grounding,
            "structured_abstention_evidence_items": 0, "policy_id": POLICY_ID})
    unique_sources = list({source["path"]: source for source in sources}.values())
    policy = POLICY if review_mode == "comparison" else {
        "policy_id": "actual_response_human_correction_v1", "candidate_1": "Exact audited actual HF response.",
        "candidate_2": "Absent: only an actual reviewer may supply a correction or ordering.",
        "label_access": "Dataset reference labels are reviewer context only, outside inference messages.",
        "limitations": ["Unchanged/tied/skipped responses create no ordered preference.",
                        "No correction or preferred response is generated by this preparation."]}
    summary = {"schema_version": 1, "kind": "preference_candidate_preparation", "policy_id": policy["policy_id"],
        "review_mode": review_mode,
        "sources": unique_sources, "count": len(candidates), "counts_by_split": counts,
        "contrasts": dict(Counter(row["contrast"] for row in audit)), "human_decisions": 0,
        "training_eligible": False, "review_status": "candidates_only_awaiting_blinded_export_and_actual_review",
        "cohort": cohort_source, "dataset_manifest": fingerprint(manifest),
        "prompt_serialization": "telemetry_columnar_v1", "model_variant": "main",
        "test_prompts_used": False, "policy": policy}
    return publish_packet(output_dir, summary, {"candidates.jsonl": candidates, "audit.jsonl": audit, "policy.json": policy})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source-index", "cohort", "manifest", "bt-dir", "output-dir"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--bt-subdir", default="enriched-bt")
    parser.add_argument("--template-dir", type=Path)
    parser.add_argument("--review-mode", choices=("comparison", "correction"), default="comparison")
    args = parser.parse_args(argv)
    result = prepare_candidates(args.source_index, args.cohort, args.manifest, args.bt_dir, args.output_dir,
                                bt_subdir=args.bt_subdir, template_dir=args.template_dir, review_mode=args.review_mode)
    print(canonical({"count": result["count"], "counts_by_split": result["counts_by_split"],
                     "contrasts": result["contrasts"], "human_decisions": 0, "training_eligible": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
