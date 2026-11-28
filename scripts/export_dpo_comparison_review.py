#!/usr/bin/env python
"""Export blinded, evaluation-only comparisons of matched real dev responses.

The prospective training exporter deliberately requires train and dev examples.
This separate exporter retains its response/provenance validators and packet
format without inventing a training example to admit a dev-only evaluation.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys
import zipfile

if __name__ == '__main__':
    sys.dont_write_bytecode = True

from telemetry_reasoning.eval.contracts import read_predictions
from telemetry_reasoning.eval.review import (
    canonical, check_sources, digest, fingerprint, loads, publish_packet, read_jsonl,
)
from telemetry_reasoning.models.llm import parse_response
from telemetry_reasoning.models.preference_review import _response, _source_candidate
from telemetry_reasoning.models.prompts import DEFAULT_TEMPLATE_DIR, TEMPLATE_FILENAMES, build_prompt
from telemetry_reasoning.models.training_data import _bt_path, _split_index
from telemetry_reasoning.schemas import PairedBehaviorTree
from render_review_ui import render_review_ui


TASKS = ("pick_up_object", "transport_object")
FIELDS = ("predicted_failure_mode", "predicted_subtask", "explanation", "evidence", "status")
INSTRUCTIONS = """Evaluation-only anonymous response comparison

Compare the two complete responses using the supplied observations and reference
failure labels. Prefer the response with better factual support, exact evidence,
stage localization, causal restraint and appropriate uncertainty. Fewer
unsupported claims is better. Clear prose alone does not establish correctness.

The two candidates are randomized independently for each item. Neither candidate
is preselected as preferred. Choose a genuine preference with a rationale, or
tie, skip or disputed. Do not edit these actual model responses for evaluation.
Save the downloaded decisions for analysis. These original dev cases stay out of
training. Cases with identical usable responses have no contrast to review;
execution/response errors remain counted in the automatic evaluation.
"""


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _cohort_rows(cohort, manifest):
    declared, dataset = loads(cohort.read_bytes()), loads(manifest.read_bytes())
    if (declared.get("schema_version") != 1
            or declared.get("kind") != "prospective_preference_cohort"
            or declared.get("scope") != "fitting_pairs_within_existing_train_dev_groups"
            or declared.get("synthetic") is not False or declared.get("test_data_used") is not False
            or declared.get("dataset_manifest_sha256") != fingerprint(manifest)["sha256"]
            or dataset.get("synthetic") is True):
        raise ValueError("comparison requires the original source-bound real train/dev cohort")
    index = _split_index(dataset)
    rows = declared.get("pairs")
    if not isinstance(rows, list) or len(rows) != 12 or declared.get("counts") != {"train": 8, "dev": 4}:
        raise ValueError("comparison requires the original eight-train/four-dev pilot cohort")
    context, reserve = declared.get("context_tokens"), declared.get("reserved_output_tokens")
    if (type(context) is not int or not 0 < context <= 65536
            or type(reserve) is not int or not 0 < reserve < context):
        raise ValueError("cohort context and output budgets are invalid")
    seen, counts = set(), Counter()
    for row in rows:
        key = row["task"], row["pair_id"]
        original = index.get(key)
        if (key in seen or original is None or row.get("split") not in ("train", "dev")
                or (row["split"], str(row["initial_condition_id"])) !=
                   (original["split"], original["initial_condition_id"])
                or type(row.get("input_tokens")) is not int or row["input_tokens"] < 1
                or row["input_tokens"] + reserve > context):
            raise ValueError("cohort duplicates an identity, changes an original split/group, or exceeds its budget")
        seen.add(key)
        counts[row["task"], row["split"]] += 1
    if counts != Counter({(task, split): n for task in TASKS for split, n in (("train", 4), ("dev", 2))}):
        raise ValueError("pilot cohort must retain four train and two dev cases per task")
    return declared, index, sorted((row for row in rows if row["split"] == "dev"),
                                   key=lambda row: (row["task"], row["pair_id"]))


def _sources_for_run(root, task, expected, prompts, sources):
    """Bind each real prediction to its exact prompt and preserved raw output."""
    directory = root / task
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("actual inference sources must use real task directories")
    paths = [directory / name for name in ("run_manifest.json", "main.jsonl", "completions.jsonl")]
    sources.extend(fingerprint(path) for path in paths)
    run = loads(paths[0].read_bytes())
    parsed = read_predictions(paths[1])
    raw = read_jsonl(paths[2])
    requests = run.get("requests", [])
    if (run.get("backend") != "hf" or run.get("synthetic") is not False or parsed.invalid
            or run.get("variants") != ["main"]):
        raise ValueError("evaluation sources require real main-only HF output")
    def indexed(records, label):
        keys = [(record.get("pair_id"), record.get("model_variant")) for record in records]
        if len(set(keys)) != len(keys) or any(key[1] != "main" or key[0] not in expected for key in keys):
            raise ValueError(f"{label} contains duplicate or foreign dev identities")
        return {key[0]: record for key, record in zip(keys, records)}
    predictions = indexed([record.model_dump(mode="json") for record in parsed.records], "predictions")
    requests = indexed(requests, "requests")
    completions = indexed(raw, "completions")
    if set(predictions) != expected or set(requests) != expected:
        raise ValueError("predictions and requests must cover every fixed dev case")
    responses = {}
    for pair in sorted(expected):
        prompt, prediction, request = prompts[task, pair], predictions[pair], requests[pair]
        if (request.get("prompt_sha256") != prompt.prompt_sha256
                or request.get("status") != prediction["status"] or prediction.get("backend") != "hf"):
            raise ValueError("actual response request/prompt/status provenance disagrees")
        completion = completions.get(pair)
        if completion is None:
            if prediction["status"] != "error" or request.get("completion_sha256") is not None:
                raise ValueError("usable response is missing its actual raw completion")
            responses[pair] = None
            continue
        text = completion.get("text")
        if not isinstance(text, str):
            raise ValueError("actual raw completion text must be preserved")
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if (any(record.get("completion_sha256") != sha for record in (request, completion))
                or completion.get("prompt_sha256") != prompt.prompt_sha256
                or completion.get("messages") != prompt.messages or completion.get("backend") != "hf"
                or completion.get("status") != prediction["status"]):
            raise ValueError("actual raw text, exact prompt, status and hashes disagree")
        if prediction["status"] == "error":
            responses[pair] = None
            continue
        if completion.get("finish_reason") != "eos" or type(completion.get("output_tokens")) is not int or completion["output_tokens"] < 1:
            responses[pair] = None
            continue
        response = {field: prediction[field] for field in FIELDS}
        reparsed = parse_response(
            text, prompt, pair, "hf",
            response_policy=run.get("response_policy", "strict_json_v1"),
        )
        if canonical({field: reparsed[field] for field in FIELDS}) != canonical(response):
            raise ValueError("actual raw response differs from its parsed prediction")
        canonical_response = _response(canonical(response), prompt, pair, observed_protocol=True)
        candidate = {"response": canonical_response, "source": {
            "kind": "model_output", "prediction_file": str(paths[1].resolve()), "run_file": str(paths[0].resolve())}}
        provenance = _source_candidate(candidate, canonical_response, (task, pair, "main"),
                                       prompt.prompt_sha256, sources)
        responses[pair] = (canonical_response, provenance)
    return responses


def _comparison_binding(comparison_dir, sources, before_dir, after_dir):
    """Require an independently validated matched comparison over these bytes."""
    report_path = Path(comparison_dir) / "comparison.json"
    report = loads(report_path.read_bytes())
    if (report.get("comparison_valid") is not True
            or report.get("kind") != "paired_small_dpo_pilot" or report.get("split") != "dev"
            or report.get("test_data_used") is not False or report.get("n_pairs") != 4):
        raise ValueError("human comparison requires a valid matched automatic comparison")
    recorded = report.get("sources")
    if not isinstance(recorded, list) or not recorded:
        raise ValueError("automatic comparison must retain exact source fingerprints")
    check_sources(recorded)
    fingerprints = {record["path"]: record for record in recorded}
    if any(fingerprints.get(record["path"]) != record for record in sources):
        raise ValueError("automatic comparison does not bind all supplied evaluation sources")
    for task in TASKS:
        for condition, root in (("before", before_dir), ("after", after_dir)):
            recorded_manifest = report.get("tasks", {}).get(task, {}).get(condition, {}).get("manifest")
            if recorded_manifest != fingerprint(root / task / "run_manifest.json"):
                raise ValueError("before/after source roles differ from the validated comparison")
    return fingerprint(report_path)


def export_comparison_review(*, before_dir, after_dir, bt_dir, manifest, cohort,
                             comparison_dir, output_dir, seed=723):
    before_dir, after_dir, bt_dir, manifest, cohort, output = map(
        Path, (before_dir, after_dir, bt_dir, manifest, cohort, output_dir))
    if type(seed) is not int or seed < 0:
        raise ValueError("review seed must be a nonnegative integer")
    if output.exists() or output.is_symlink():
        raise ValueError("review output directory must be absent")
    for source in (before_dir, after_dir, bt_dir, manifest, cohort, Path(comparison_dir)):
        if source.is_symlink() or source.resolve() == output.resolve() or source.resolve() in output.resolve().parents:
            raise ValueError("review output must be separate from real evaluation inputs")
    declared, index, dev = _cohort_rows(cohort, manifest)
    input_sources = [fingerprint(path) for path in (manifest, cohort)]
    trees, prompts, bts = {}, {}, {}
    for task in TASKS:
        expected = {f"pair_{row['pair_id']}_bt.json" for row in dev if row["task"] == task}
        task_bt = bt_dir / task / "bt"
        if task_bt.is_symlink() or {path.name for path in task_bt.glob("*.json")} != expected:
            raise ValueError("BT directory must contain exactly the original fixed dev cases")
    for row in dev:
        task, pair = key = row["task"], row["pair_id"]
        path = _bt_path(bt_dir, task, pair, "bt")
        bt = fingerprint(path)
        tree = PairedBehaviorTree.model_validate_json(path.read_bytes())
        original = index[key]
        if ((tree.metadata.task.value, tree.metadata.pair_id) != key
                or tree.metadata.failure_mode.value != original["failure_mode"]
                or any(f"{task}/{getattr(tree.metadata, kind + '_file')}" != original[kind + "_file"]
                       for kind in ("success", "failure"))):
            raise ValueError("evaluation BT identity/labels differ from original dev manifest")
        prompt = build_prompt(tree, "main", serialization="telemetry_columnar_v1")
        if row.get("prompt_sha256") != prompt.prompt_sha256:
            raise ValueError("evaluation prompt differs from its source-bound dev cohort")
        input_sources.append(bt)
        trees[key], prompts[key], bts[key] = tree, prompt, bt
    before, after = {}, {}
    for task in TASKS:
        expected = {row["pair_id"] for row in dev if row["task"] == task}
        for target, root in ((before, before_dir), (after, after_dir)):
            target.update({(task, pair): value for pair, value in
                           _sources_for_run(root, task, expected, prompts, input_sources).items()})
    input_sources = list({source["path"]: source for source in input_sources}.values())
    comparison_source = _comparison_binding(comparison_dir, input_sources, before_dir, after_dir)
    sources = [*input_sources, comparison_source, fingerprint(Path(__file__))]
    # Keep the exact validators and templates attributable without changing the
    # active training-annotation packet or its source-bound modules.
    import telemetry_reasoning.models.preference_review as validators
    import telemetry_reasoning.models.prompts as prompt_module
    sources.extend(fingerprint(path) for path in (Path(validators.__file__), Path(prompt_module.__file__),
        *(Path(validators.__file__).with_name(name) for name in (
            "llm.py", "prompt_serialization.py", "training_data.py", "constrained_bytes.py")),
        *(DEFAULT_TEMPLATE_DIR / name for name in TEMPLATE_FILENAMES.values())))
    changed, coverage = [], []
    for row in dev:
        key = row["task"], row["pair_id"]
        status = ("unreviewable" if before[key] is None or after[key] is None else
                  "unchanged" if before[key][0] == after[key][0] else "changed_usable")
        coverage.append({"task": key[0], "pair_id": key[1], "split": "dev", "status": status})
        if status == "changed_usable":
            changed.append(row)
    check_sources(sources)
    output.mkdir(parents=True)
    counts = dict(Counter(row["status"] for row in coverage))
    receipt = {"schema_version": 1, "kind": "dpo_comparison_review_export", "evaluation_only": True,
               "comparison_valid": True, "expected_dev_cases": 4, "coverage": coverage,
               "counts": {key: counts.get(key, 0) for key in ("changed_usable", "unchanged", "unreviewable")},
               "automatic_evaluation_denominator": 4, "human_decisions": 0, "training_eligible": False,
               "test_data_used": False, "sources": sources}
    if not changed:
        receipt["status"] = "no_changed_usable_responses"
        _write(output / "review_export.json", receipt)
        return receipt
    derived = {**declared, "pairs": changed, "counts": {"train": 0, "dev": len(changed)},
               "evaluation_only": True, "training_eligible": False,
               "parent_cohort": fingerprint(cohort), "selection_policy": "distinct_usable_matched_dev_responses_only"}
    derived_path = output / "dev-review-cohort.json"
    _write(derived_path, derived)
    sources.append(fingerprint(derived_path))
    rng = random.Random(seed)
    rng.shuffle(changed)
    blinded, private = [], []
    for number, row in enumerate(changed, 1):
        key = row["task"], row["pair_id"]
        prompt, tree = prompts[key], trees[key]
        candidates = [before[key], after[key]]
        rng.shuffle(candidates)
        item = {"item_id": f"P{number:04d}", "task": key[0], "messages": prompt.messages,
                "review_mode": "comparison", "prompt_sha256": prompt.prompt_sha256,
                "bt_sha256": bts[key]["sha256"],
                "reference_failure_mode": tree.metadata.failure_mode.value,
                "reference_failed_subtask": tree.metadata.failed_subtask.value,
                "candidates": [{"candidate_id": f"C{i + 1}", "response": loads(candidate[0])}
                               for i, candidate in enumerate(candidates)]}
        item["item_sha256"] = digest(item)
        blinded.append(item)
        private.append({"item_id": item["item_id"], "item_sha256": item["item_sha256"],
            "task": key[0], "pair_id": key[1], "model_variant": "main", "split": "dev",
            "initial_condition_id": index[key]["initial_condition_id"], "bt": bts[key],
            "prompt_sha256": prompt.prompt_sha256,
            "candidates": {f"C{i + 1}": candidate[1] for i, candidate in enumerate(candidates)}})
    packet_id = digest({"sources": sources, "items": private,
                        "scope": "evaluation_only_original_dev_before_after_dpo", "seed": seed})
    template = [{"packet_id": packet_id, "item_id": item["item_id"], "item_sha256": item["item_sha256"],
                 "bt_sha256": item["bt_sha256"], "prompt_sha256": item["prompt_sha256"],
                 "annotation_id": "", "reviewer_id": "", "reviewed_at": "", "decision": "",
                 "chosen_candidate_id": None, "rejected_candidate_id": None,
                 "chosen_response": None, "rejected_response": None, "rationale": ""} for item in blinded]
    packet = publish_packet(output / "packet", {
        "schema_version": 1, "kind": "preference_review", "packet_id": packet_id,
        "review_mode": "comparison", "evaluation_only": True, "training_eligible": False,
        "sources": sources, "bt_dir": str(bt_dir.resolve()), "manifest_path": str(manifest.resolve()),
        "manifest_sha256": fingerprint(manifest)["sha256"], "bt_subdir": "bt",
        "template_dir": str(DEFAULT_TEMPLATE_DIR.resolve()), "prompt_serialization": "telemetry_columnar_v1",
        "scope": "evaluation_only_original_dev_before_after_dpo", "seed": seed, "variants": ["main"],
        "rows": {"train": 0, "dev": len(changed)}, "n_items": len(changed), "min_raters": 1,
        "split_unit": "(task, initial_condition_id)", "fitting_cohort": fingerprint(derived_path),
        "review_status": "awaiting_human_evaluation_only", "excluded_splits": ["train", "test"],
        "reference_labels": "dataset_mode_and_subtask_v1", "private_files": ["private_key.jsonl"],
        "reviewer_files": ["blinded.jsonl", "decisions_template.jsonl"]},
        {"blinded.jsonl": blinded, "private_key.jsonl": private, "decisions_template.jsonl": template})
    render_review_ui(packet_dir=output / "packet", output_dir=output / "workbooks", seed=seed,
                     instructions=INSTRUCTIONS)
    (output / "REVIEW_INSTRUCTIONS.txt").write_text(INSTRUCTIONS, encoding="utf-8")
    visible = [(output / "packet" / name, name) for name in packet["reviewer_files"]]
    visible += [(output / "workbooks" / name, name) for name in ("workbook.html", "workbook.md")]
    visible.append((output / "REVIEW_INSTRUCTIONS.txt", "REVIEW_INSTRUCTIONS.txt"))
    archive_path = output / "reviewer-packet.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, name in visible:
            archive.write(path, name)
    with zipfile.ZipFile(archive_path) as archive:
        if set(archive.namelist()) != {name for _, name in visible}:
            raise ValueError("reviewer archive file set changed")
        if any(archive.read(name) != path.read_bytes() for path, name in visible):
            raise ValueError("reviewer archive bytes changed")
    check_sources(sources)
    receipt.update(status="awaiting_human_evaluation_only", packet_id=packet_id,
                   packet=fingerprint(output / "packet/packet_manifest.json"),
                   reviewer_zip=fingerprint(archive_path), reviewer_zip_visible_files_only=True)
    _write(output / "review_export.json", receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before-dir", "after-dir", "bt-dir", "manifest", "cohort", "comparison-dir", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=723)
    try:
        report = export_comparison_review(**vars(parser.parse_args(argv)))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(f"comparison review error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({key: report[key] for key in ("status", "counts", "training_eligible")}, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
