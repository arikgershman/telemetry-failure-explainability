#!/usr/bin/env python
"""Count every selected train/dev prompt and complete supplied preference pair.

CPU tokenizer only. Test predictions and telemetry are never opened. Oversized,
missing and malformed selected records remain in the audit denominator.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

from telemetry_reasoning.experiments import _json, load_cpu_tokenizer, prompt_token_count
from telemetry_reasoning.models.prompt_serialization import COLUMNAR, LEGACY, SERIALIZATIONS
from telemetry_reasoning.models.prompts import DEFAULT_TEMPLATE_DIR, TEMPLATE_FILENAMES, build_prompt
from telemetry_reasoning.models.training_data import verify_training_data
from telemetry_reasoning.schemas import PairedBehaviorTree, Task

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("scripts/audit_token_budgets.py", "src/telemetry_reasoning/models/prompts.py",
           "src/telemetry_reasoning/models/prompt_serialization.py", "src/telemetry_reasoning/schemas.py",
           "src/telemetry_reasoning/models/training_data.py", "src/telemetry_reasoning/experiments.py",
           "configs/tokenizer-llama31.json")


def fingerprint(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file(): raise ValueError(f"expected regular input: {path}")
    raw = path.read_bytes()
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw)}


def training_lengths(tokenizer, row, maximum_length):
    """Match current TRL0.15.2 separate-tokenization-plus-EOS exactly.

    Also report whole-chat tokenization, since the boundary policy matters when
    a later pinned training runtime is qualified. Nothing is truncated.
    """
    prompt = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if tokenizer.eos_token_id is None: raise ValueError("training tokenizer needs EOS")
    result = {"prompt_tokens": len(prompt_ids), "eos_token_id": tokenizer.eos_token_id,
              "policy": "trl_0_15_2_separate_completion_tokenization_append_eos"}
    for label in ("chosen", "rejected"):
        full = tokenizer.apply_chat_template(row["prompt"] + row[label], tokenize=False, add_generation_prompt=False)
        if not full.startswith(prompt): raise ValueError("training chat template changes its generation prefix")
        completion_ids = tokenizer(full[len(prompt):], add_special_tokens=False)["input_ids"]
        result[f"{label}_completion_tokens_before_appended_eos"] = len(completion_ids)
        result[f"{label}_completion_last_token_before_appended_eos"] = completion_ids[-1] if completion_ids else None
        result[f"{label}_completion_tokens"] = len(completion_ids) + 1
        result[f"{label}_total_tokens"] = len(prompt_ids) + len(completion_ids) + 1
        result[f"{label}_whole_chat_tokens"] = len(tokenizer(full, add_special_tokens=False)["input_ids"])
    result["maximum_total_tokens"] = max(result[f"{label}_total_tokens"] for label in ("chosen", "rejected"))
    result["fits"] = result["maximum_total_tokens"] <= maximum_length
    return result


def audit_prompts(bt_root, split_manifest, tokenizer, *, splits=("train", "dev"),
                  serializations=(LEGACY, COLUMNAR), context_tokens=8192, reserved_output_tokens=512,
                  template_dir=None, bt_subdir="enriched-bt"):
    if not splits or set(splits) - {"train", "dev"} or len(set(splits)) != len(splits):
        raise ValueError("audit selected train/dev splits only, without duplicates")
    if not serializations or set(serializations) - set(SERIALIZATIONS) or len(set(serializations)) != len(serializations):
        raise ValueError("invalid or duplicate prompt serialization")
    if (Path(bt_subdir).name != bt_subdir or bt_subdir in {"", ".", ".."}
            or not 0 < reserved_output_tokens < context_tokens <= 131072):
        raise ValueError("invalid BT subdirectory or explicit token budgets")
    index = split_manifest.get("splits")
    if not isinstance(index, dict): raise ValueError("split manifest must contain splits")
    identities, groups = set(), {}
    # Inspect split identities to prove grouping, but open only selected BTs.
    for split, records in index.items():
        if split not in {"train", "dev", "test"} or not isinstance(records, list):
            raise ValueError("invalid split manifest")
        for record in records:
            task, pair, condition = record["task"], record["pair_id"], str(record["initial_condition_id"])
            Task(task)
            if not isinstance(pair, str) or Path(pair).name != pair or pair in {"", ".", ".."}:
                raise ValueError("invalid task-local pair identity")
            if (task, pair) in identities: raise ValueError("duplicate split identity")
            identities.add((task, pair))
            if (task, condition) in groups and groups[task, condition] != split:
                raise ValueError("initial-condition group crosses splits")
            groups[task, condition] = split
    rows, inputs = [], []
    for split in splits:
        for record in index.get(split, []):
            task, pair = record["task"], record["pair_id"]
            path = Path(bt_root) / task / bt_subdir / f"pair_{pair}_bt.json"
            tree = None
            input_error = None
            try:
                original = fingerprint(path)
                tree = PairedBehaviorTree.model_validate_json(path.read_bytes())
                if tree.metadata.task.value != task or tree.metadata.pair_id != pair:
                    raise ValueError("BT task/pair disagrees with split manifest")
                inputs.append(original)
            except (OSError, ValueError, TypeError) as exc:
                input_error = {"type": type(exc).__name__, "message": str(exc)[:1000]}
            for serialization in serializations:
                for variant in ("baseline_2", "baseline_3", "main"):
                    row = {"split": split, "task": task, "pair_id": pair,
                           "initial_condition_id": str(record["initial_condition_id"]),
                           "model_variant": variant, "serialization": serialization}
                    if input_error:
                        row.update(status="input_error", error=input_error, fits=False)
                    else:
                        try:
                            prompt = build_prompt(tree, variant, template_dir=template_dir, serialization=serialization)
                            count = prompt_token_count(tokenizer, prompt)
                            row.update(status="counted", input_tokens=count, reserved_output_tokens=reserved_output_tokens,
                                       required_total_tokens=count + reserved_output_tokens,
                                       context_tokens=context_tokens, fits=count + reserved_output_tokens <= context_tokens,
                                       prompt_sha256=prompt.prompt_sha256)
                        except (ValueError, TypeError, KeyError) as exc:
                            row.update(status="prompt_error", error={"type": type(exc).__name__, "message": str(exc)[:1000]}, fits=False)
                    rows.append(row)
    summary = defaultdict(list)
    for row in rows:
        summary[(row["split"], row["task"], row["model_variant"], row["serialization"])].append(row)
    summaries = []
    for key, selected in sorted(summary.items()):
        lengths = [row["input_tokens"] for row in selected if row["status"] == "counted"]
        summaries.append({**dict(zip(("split", "task", "model_variant", "serialization"), key)),
                          "intended_requests": len(selected), "counted_requests": len(lengths),
                          "fitting_requests": sum(row["fits"] for row in selected),
                          "minimum_input_tokens": min(lengths) if lengths else None,
                          "maximum_input_tokens": max(lengths) if lengths else None})
    expected = sum(len(index.get(split, [])) for split in splits) * len(serializations) * 3
    assert len(rows) == expected
    return {"schema_version": 1, "scope": "selected_train_dev_only", "intended_requests": expected,
            "refusal_policy": "explicit_refusal_no_truncation_full_cohort_denominator",
            "representation_acceptance": "prototype_measured_not_frozen",
            "training_choice_coverage": "not_supplied", "rows": rows, "summary": summaries, "inputs": inputs}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bt-root", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True, help="frozen dataset_splits.json")
    parser.add_argument("--split", action="append", choices=("train", "dev"))
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--serialization", action="append", choices=SERIALIZATIONS)
    parser.add_argument("--context-tokens", type=int, default=8192)
    parser.add_argument("--reserved-output-tokens", type=int, default=512)
    parser.add_argument("--training-max-length", type=int, default=8192)
    parser.add_argument("--training-export", type=Path, action="append", help="optional genuine or explicitly synthetic formatted export")
    parser.add_argument("--template-dir", type=Path)
    parser.add_argument("--bt-subdir", default="enriched-bt")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.output.exists() or args.output.is_symlink(): raise ValueError("output file must be absent")
        sources = [fingerprint(ROOT / name) for name in SOURCES]
        templates = args.template_dir or DEFAULT_TEMPLATE_DIR
        inputs = [fingerprint(args.splits), *(fingerprint(templates / name) for name in TEMPLATE_FILENAMES.values())]
        tokenizer, lock = load_cpu_tokenizer(args.tokenizer_dir)
        report = audit_prompts(args.bt_root, _json(args.splits), tokenizer, splits=tuple(args.split or ("train", "dev")),
                               serializations=tuple(args.serialization or SERIALIZATIONS),
                               context_tokens=args.context_tokens, reserved_output_tokens=args.reserved_output_tokens,
                               template_dir=templates, bt_subdir=args.bt_subdir)
        report.update(source_files=sources, tokenizer_lock=lock, training_rows=[])
        for directory in args.training_export or []:
            receipt = verify_training_data(directory, check_inputs=False)
            inputs.extend(fingerprint(directory / name) for name in ("training_manifest.json", "records.jsonl"))
            sidecar = [json.loads(line) for line in (directory / "records.jsonl").read_text().splitlines() if line.strip()]
            identities = {(row["split"], row["row"]): row for row in sidecar}
            for split in ("train", "dev"):
                path = directory / f"dpo/{split}.jsonl"
                inputs.append(fingerprint(path))
                for index, line in enumerate(path.read_text().splitlines()):
                    if not line.strip(): raise ValueError("blank training export row")
                    record = identities[split, index]
                    report["training_rows"].append({"export": str(directory.resolve()), "split": split, "row": index,
                        "task": record["task"], "pair_id": record["pair_id"], "model_variant": record["model_variant"],
                        "preference_mode": receipt["preference_mode"],
                        **training_lengths(tokenizer, json.loads(line), args.training_max_length)})
        if args.training_export: report["training_choice_coverage"] = "all_rows_in_supplied_exports_counted"
        report["inputs"].extend(inputs)
        for expected in [*sources, *report["inputs"]]:
            if fingerprint(expected["path"]) != expected:
                raise ValueError("input/source changed while auditing; receipt not published")
        raw = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream: stream.write(raw)
        print(json.dumps({"output": str(args.output.resolve()), "intended_requests": report["intended_requests"],
                          "fitting_requests": sum(row["fits"] for row in report["rows"]),
                          "training_rows": len(report["training_rows"])}))
        return 1 if any(row["status"] != "counted" for row in report["rows"]) else 0
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"token-budget error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
