#!/usr/bin/env python
"""Audit complete prospective candidate sequences without asserting preferences.

C1 and C2 occupy arbitrary internal chosen/rejected slots only to reuse the
training sequence audit. No candidate ordering, human decision, training export,
or GPU qualification is created. Only the synthetic shape plan goes to the GPU.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

from telemetry_reasoning.eval.review import (
    check_sources, digest, fingerprint, loads, read_jsonl, verify_packet,
)
from telemetry_reasoning.experiments import load_cpu_tokenizer
from telemetry_reasoning.models.constrained_bytes import validate_completion_text
from telemetry_reasoning.models.llm import parse_response
from telemetry_reasoning.models.prompts import build_prompt
from telemetry_reasoning.models.training_data import _split_index
from telemetry_reasoning.models.training_qualification import audit_complete_sequences
from telemetry_reasoning.schemas import PairedBehaviorTree


ROOT = Path(__file__).resolve().parents[1]
PROBE_LENGTHS = [24576, 32768, 49152, 57344]
COMPLETION_TOKENS = 512
RESPONSE_FIELDS = ("predicted_failure_mode", "predicted_subtask", "explanation", "evidence", "status")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _response_wire(response, prompt, pair_id):
    """Match prepare_training_data(response_serialization='observed_json_v2')."""
    parsed = parse_response(json.dumps(response, ensure_ascii=False, allow_nan=False), prompt, pair_id, "stub")
    if parsed["status"] == "error":
        raise ValueError("capacity candidates must be usable ok/abstain responses")
    wire = json.dumps({name: parsed[name] for name in RESPONSE_FIELDS},
                      ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if validate_completion_text(prompt, wire, max_new_tokens=65536).get("complete") is not True:
        raise ValueError("candidate cannot be emitted by observed_json_v2")
    return wire


def _range(values):
    return {"minimum": min(values), "maximum": max(values)}


def audit_preference_capacity(packet, cohort, tokenizer_dir, output_dir):
    packet, cohort, tokenizer_dir, output = map(Path, (packet, cohort, tokenizer_dir, output_dir))
    if output.exists() or output.is_symlink():
        raise ValueError("capacity audit output must be absent")
    manifest = verify_packet(packet, "preference_review")
    cohort_source = fingerprint(cohort)
    fitting = manifest.get("fitting_cohort", {})
    if any(fitting.get(name) != cohort_source[name] for name in ("sha256", "size_bytes")):
        raise ValueError("packet must bind this exact prospective fitting cohort")
    declared = loads(cohort.read_bytes())
    if (declared.get("schema_version") != 1 or declared.get("kind") != "prospective_preference_cohort"
            or declared.get("scope") != "fitting_pairs_within_existing_train_dev_groups"
            or declared.get("synthetic") is not False or declared.get("test_data_used") is not False
            or manifest.get("prompt_serialization") != "telemetry_columnar_v1"
            or manifest.get("variants") != ["main"]):
        raise ValueError("capacity audit requires a real train/dev columnar main cohort")
    context, reserve = declared.get("context_tokens"), declared.get("reserved_output_tokens")
    if (type(context) is not int or not 0 < context <= 65536
            or type(reserve) is not int or not 0 < reserve < context):
        raise ValueError("cohort requires an explicit bounded context and output reserve")
    dataset_source = fingerprint(manifest["manifest_path"])
    if dataset_source["sha256"] != declared.get("dataset_manifest_sha256"):
        raise ValueError("capacity cohort dataset manifest differs from packet")
    index = _split_index(loads(Path(manifest["manifest_path"]).read_bytes()))
    cohort_rows = {}
    for row in declared.get("pairs", []):
        key = row["task"], row["pair_id"]
        original = index.get(key)
        if (key in cohort_rows or original is None or row.get("split") not in ("train", "dev")
                or (row["split"], str(row["initial_condition_id"])) !=
                   (original["split"], original["initial_condition_id"])):
            raise ValueError("capacity cohort duplicates or changes an original train/dev group")
        cohort_rows[key] = row
    expected_counts = {split: sum(row["split"] == split for row in cohort_rows.values())
                       for split in ("train", "dev")}
    if not all(expected_counts.values()) or declared.get("counts") != expected_counts:
        raise ValueError("capacity cohort counts must include nonempty train and dev")
    items, private_rows = read_jsonl(packet / "blinded.jsonl"), read_jsonl(packet / "private_key.jsonl")
    private = {row["item_id"]: row for row in private_rows}
    if len(private) != len(private_rows) or len({row["item_id"] for row in items}) != len(items):
        raise ValueError("capacity packet contains duplicate item identities")
    if set(private) != {row["item_id"] for row in items} or len(items) != len(cohort_rows):
        raise ValueError("capacity packet does not exactly cover the fitting cohort")
    tokenizer, lock = load_cpu_tokenizer(tokenizer_dir)
    if not tokenizer.chat_template or tokenizer.eos_token_id is None:
        raise ValueError("capacity audit requires locked chat template and EOS")
    sources = [fingerprint(packet / "packet_manifest.json"), cohort_source, dataset_source,
               *[fingerprint(packet / name) for name in ("blinded.jsonl", "private_key.jsonl")],
               fingerprint(ROOT / "configs/tokenizer-llama31.json"), fingerprint(__file__)]
    sources.extend(fingerprint(tokenizer_dir / name) for name in lock["files"])
    sources.extend(fingerprint(ROOT / "src/telemetry_reasoning/models" / name) for name in (
        "training_qualification.py", "training_data.py", "prompts.py", "prompt_serialization.py",
        "constrained_bytes.py", "llm.py"))
    rows = {"train": [], "dev": []}
    origins = {"train": [], "dev": []}
    seen = set()
    for item in items:
        key = private[item["item_id"]]
        identity = key["task"], key["pair_id"]
        declaration = cohort_rows.get(identity)
        if identity in seen or declaration is None:
            raise ValueError("capacity packet changes a cohort identity")
        seen.add(identity)
        if (key.get("split"), str(key.get("initial_condition_id"))) != (
                declaration["split"], str(declaration["initial_condition_id"])):
            raise ValueError("capacity packet changes a cohort split or condition group")
        if (key.get("model_variant") != "main" or item.get("task") != identity[0]
                or key.get("item_sha256") != item.get("item_sha256")
                or digest({k: v for k, v in item.items() if k != "item_sha256"}) != item.get("item_sha256")):
            raise ValueError("capacity packet item hash or identity differs")
        tree = PairedBehaviorTree.model_validate_json(Path(key["bt"]["path"]).read_bytes())
        prompt = build_prompt(tree, "main", template_dir=manifest["template_dir"],
                              serialization=manifest["prompt_serialization"])
        if (prompt.messages != item["messages"] or any(value != prompt.prompt_sha256 for value in (
                key["prompt_sha256"], item["prompt_sha256"], declaration["prompt_sha256"]))
                or item["bt_sha256"] != key["bt"]["sha256"]):
            raise ValueError("capacity packet prompt/BT hash differs from frozen inputs")
        candidates = item.get("candidates")
        if (not isinstance(candidates, list) or len(candidates) != 2
                or {candidate.get("candidate_id") for candidate in candidates} != {"C1", "C2"}):
            raise ValueError("capacity pilot audit requires exactly two C1/C2 candidate slots")
        candidates = sorted(candidates, key=lambda candidate: candidate["candidate_id"])
        wires = []
        for candidate in candidates:
            try:
                wires.append(_response_wire(candidate["response"], prompt, key["pair_id"]))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{item['item_id']}/{candidate['candidate_id']}: {exc}") from exc
        rows[key["split"]].append({"prompt": prompt.messages,
                                   "chosen": [{"role": "assistant", "content": wires[0]}],
                                   "rejected": [{"role": "assistant", "content": wires[1]}]})
        origins[key["split"]].append((item, key, declaration, wires))
    sequences, _ = audit_complete_sequences(rows, tokenizer, context)
    audits, over_tail = [], []
    for split, records in sequences.items():
        for sequence, (item, key, declaration, wires) in zip(records, origins[split], strict=True):
            prompt_ids = sequence["prompt_ids"]
            n_prompt = len(prompt_ids)
            if type(declaration.get("input_tokens")) is not int or declaration["input_tokens"] != n_prompt:
                raise ValueError("complete-sequence prompt count differs from original cohort token audit")
            if n_prompt + reserve > context:
                raise ValueError("cohort prompt plus complete reserved output exceeds context; no truncation allowed")
            if n_prompt + reserve > PROBE_LENGTHS[-1]:
                raise ValueError("cohort prompt plus output reserve exceeds the bounded pilot's longest shape")
            candidate_audits = []
            for slot, wire, alternative in zip(("C1", "C2"), wires, ("chosen_ids", "rejected_ids"), strict=True):
                completion = sequence[alternative]
                if completion.count(tokenizer.eos_token_id) != 1:
                    raise ValueError("candidate assistant turn must contain exactly one rendered EOS")
                full = prompt_ids + completion
                candidate_audits.append({"candidate_id": slot, "wire_sha256": _sha(wire.encode("utf-8")),
                    "completion_tokens_including_eos": len(completion), "total_tokens": len(full),
                    "completion_ids_sha256": digest(completion), "full_ids_sha256": digest(full),
                    "completion_loss_mask_sha256": digest([0] * n_prompt + [1] * len(completion)),
                    "all_ones_attention_mask_sha256": digest([1] * len(full)),
                    "exact_prompt_token_prefix": True, "rendered_eos_count": 1,
                    "covered_by_pilot_completion_tail": len(completion) <= COMPLETION_TOKENS})
                if len(completion) > COMPLETION_TOKENS:
                    over_tail.append({"item_id": item["item_id"], "candidate_id": slot,
                                      "completion_tokens_including_eos": len(completion)})
            audits.append({"item_id": item["item_id"], "item_sha256": item["item_sha256"],
                "task": key["task"], "pair_id": key["pair_id"], "split": split,
                "initial_condition_id": key["initial_condition_id"], "bt_sha256": item["bt_sha256"],
                "prompt_sha256": item["prompt_sha256"], "prompt_ids_sha256": digest(prompt_ids),
                "prompt_tokens": n_prompt, "prompt_plus_reserved_output_tokens": n_prompt + reserve,
                "arbitrary_slot_sequence_sha256": digest(sequence), "candidates": candidate_audits})
    summary = {}
    for split in ("train", "dev"):
        selected = [row for row in audits if row["split"] == split]
        summary[split] = {"items": len(selected), "candidates": 2 * len(selected),
            "prompt_tokens": _range([row["prompt_tokens"] for row in selected]),
            "complete_total_tokens": _range([candidate["total_tokens"] for row in selected for candidate in row["candidates"]]),
            "completion_tokens_including_eos": _range([candidate["completion_tokens_including_eos"]
                                                        for row in selected for candidate in row["candidates"]])}
    inputs = {source["path"]: source for source in sources}
    report = {"schema_version": 1, "kind": "prospective_candidate_complete_sequence_capacity_audit",
        "status": "completed", "created_at": datetime.now(timezone.utc).isoformat(),
        "synthetic": True, "qualified_for_project_training": False, "human_preferences_created": 0,
        "ordering_semantics": "C1/C2 are arbitrary blinded slots, never reviewer chosen/rejected decisions",
        "response_serialization": "observed_json_v2", "context_tokens": context,
        "reserved_output_tokens": reserve, "packet_id": manifest["packet_id"],
        "packet_manifest_sha256": fingerprint(packet / "packet_manifest.json")["sha256"],
        "cohort_sha256": cohort_source["sha256"], "tokenizer_lock": lock,
        "chat_template_sha256": _sha(tokenizer.chat_template.encode("utf-8")),
        "eos_token_id": tokenizer.eos_token_id, "truncation": False, "weights_loaded": False,
        "device_initialized": False, "group_coverage": manifest.get("group_coverage", []),
        "counts": expected_counts, "summary_by_split": summary,
        "candidates_exceeding_pilot_tail": over_tail, "all_candidate_completions_covered_by_pilot_tail": not over_tail,
        "inputs": list(inputs.values()), "items": audits}
    audit_raw = (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    plan = {"schema_version": 1, "synthetic": True, "qualified_for_project_training": False,
        "probe_lengths": PROBE_LENGTHS, "completion_tokens": COMPLETION_TOKENS,
        "maximum_optimizer_steps": len(PROBE_LENGTHS), "arbitrary_slot_order_is_not_preference": True,
        "real_prompt_or_candidate_token_ids_included": False,
        "audit_sha256": _sha(audit_raw), "packet_manifest_sha256": report["packet_manifest_sha256"],
        "cohort_sha256": report["cohort_sha256"], "summary_by_split": summary,
        "longest_prompt_plus_reserved_output_tokens": max(row["prompt_plus_reserved_output_tokens"] for row in audits),
        "all_candidate_completions_covered_by_pilot_tail": not over_tail,
        "candidates_exceeding_pilot_tail": over_tail,
        "scope": "synthetic shape capacity only; actual reviewed sequence qualification remains required"}
    check_sources(list(inputs.values()))
    verify_packet(packet, "preference_review")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        (stage / "candidate_capacity_audit.json").write_bytes(audit_raw)
        (stage / "shape_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        check_sources(list(inputs.values()))
        if output.exists() or output.is_symlink():
            raise ValueError("capacity audit output appeared during execution")
        os.rename(stage, output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("packet", "cohort", "tokenizer-dir", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = audit_preference_capacity(args.packet, args.cohort, args.tokenizer_dir, args.output_dir)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"capacity audit error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"status": report["status"], "counts": report["counts"],
                      "candidate_completions_above_512": len(report["candidates_exceeding_pilot_tail"]),
                      "qualified_for_project_training": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
