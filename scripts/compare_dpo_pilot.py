#!/usr/bin/env python
"""CPU-only paired evaluation of the reviewed-data DPO pilot on fixed dev inputs.

The primary control loads the same trained adapter package but disables it.
An optional literal pretraining base run checks that this is also an unchanged
baseline. Every request, including abstention and generation/validation errors,
remains in the denominator. No weights, credentials or model runtime are used.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys
from typing import Any

if __name__ == '__main__':
    sys.dont_write_bytecode = True

from telemetry_reasoning.eval.contracts import index_predictions, parse_prediction_lines
from telemetry_reasoning.eval.metrics import EvalConfig, evaluate, truth_from_rows
from telemetry_reasoning.eval.review import check_sources, digest, fingerprint, loads
from telemetry_reasoning.models.adapters import AdapterSpec, verify_adapter
from telemetry_reasoning.models.llm import LLMConfig, parse_response, response_normalization
from telemetry_reasoning.models.prompts import build_prompt
from telemetry_reasoning.models.revalidation import _helpers, _inventory
from telemetry_reasoning.models.training_data import _split_index


ROOT = Path(__file__).resolve().parents[1]
run_llm = _helpers()
SHA256 = re.compile(r"^[0-9a-f]{64}$")
METRICS = ("failure_mode_accuracy", "failed_subtask_accuracy", "joint_accuracy", "coverage",
           "abstain_rate", "error_rate")
LIMITATIONS = [
    "This deliberately selected small dev set is an exploratory pilot, not a population accuracy estimate or statistical proof of improvement.",
    "Dev preference labels can be used for evaluation; only original train preferences may update the adapter.",
    "Matching observed evidence values validates citations, not the causal correctness or completeness of an explanation.",
    "Explanation quality and unsupported narrative claims still require blinded human review of both generated responses.",
    "Artifact hashes and retained receipts establish internal consistency, not cryptographic proof of model execution.",
]


def _json(path: Path) -> dict[str, Any]:
    fingerprint(path)
    value = loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _index(records: Any, what: str) -> dict[str, dict[str, Any]]:
    if not isinstance(records, list):
        raise ValueError(f"{what} must be a list")
    result = {}
    for row in records:
        if (not isinstance(row, dict) or not isinstance(row.get("pair_id"), str)
                or not row["pair_id"] or row.get("model_variant") != "main"
                or row["pair_id"] in result):
            raise ValueError(f"invalid, duplicate or non-main identity in {what}")
        result[row["pair_id"]] = row
    return result


def _sources(manifest: dict[str, Any]) -> None:
    current = run_llm.implementation_provenance(None)
    for field in ("source_files", "prompt_template_files"):
        rows = manifest.get(field)
        if not isinstance(rows, list) or len(rows) != len(current[field]):
            raise ValueError(f"incomplete {field} provenance")
        expected = {str(Path(row["path"]).relative_to(ROOT)): row for row in current[field]}
        seen = set()
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("path"), str):
                raise ValueError(f"invalid {field} provenance")
            matches = [name for name in expected if row["path"].endswith("/" + name)]
            if len(matches) != 1 or matches[0] in seen:
                raise ValueError(f"unknown or duplicate {field} identity")
            name = matches[0]
            seen.add(name)
            if any(row.get(key) != expected[name][key] for key in ("sha256", "size_bytes")):
                raise ValueError(f"generation source/template changed: {name}")
            if field == "prompt_template_files" and row.get("model_variant") != expected[name]["model_variant"]:
                raise ValueError("prompt template variant mismatch")


def _config(manifest: dict[str, Any]) -> LLMConfig:
    value = manifest.get("config")
    if not isinstance(value, dict) or manifest.get("config_sha256") != digest(value):
        raise ValueError("inference configuration hash mismatch")
    config = LLMConfig.model_validate(value)
    if config.prompt_dir is not None:
        raise ValueError("pilot comparison requires the frozen default prompt templates")
    if (config.quantization != "bnb_nf4_bf16_v1" or config.dtype != "bfloat16"
            or config.device != "cuda" or not config.local_files_only):
        raise ValueError("pilot requires cache-only CUDA NF4 with BF16 compute; a BF16-only reference is not matched")
    if (config.prompt_serialization != "telemetry_columnar_v1"
            or config.decoding_constraint != "observed_json_v2"):
        raise ValueError("pilot requires the reviewed columnar prompts and observed_json_v2 protocol")
    if manifest.get("model") != {"id": config.model_id, "revision": config.revision,
                                 "type": "instruction_tuned"} or manifest.get("tokenizer") != {
            "id": config.model_id, "revision": config.revision}:
        raise ValueError("model/tokenizer/config identity mismatch")
    if manifest.get("decoding") != {"do_sample": False, "num_beams": 1,
            "batch_size": config.batch_size, "seed": config.seed, "max_new_tokens": config.max_new_tokens}:
        raise ValueError("decoding/config mismatch")
    return config


def _runtime(manifest: dict[str, Any], config: LLMConfig, adapter: Any, condition: str) -> dict[str, Any]:
    runtime = manifest.get("backend_provenance")
    if (manifest.get("backend") != "hf" or manifest.get("synthetic") is not False
            or not isinstance(runtime, dict) or runtime.get("weights_loaded") is not True
            or runtime.get("tokenizer_loaded") is not True):
        raise ValueError("comparison requires retained actual HF model and tokenizer load receipts")
    for name in ("dtype", "device", "batch_size", "quantization"):
        if runtime.get(name) != getattr(config, name):
            raise ValueError(f"runtime/config {name} mismatch")
    if runtime.get("effective_quantization") != {"load_in_4bit": True, "quant_type": "nf4",
            "use_double_quant": True, "compute_dtype": "bfloat16"}:
        raise ValueError("actual runtime must confirm NF4, double quantization and BF16 compute")
    for name in ("model", "tokenizer"):
        value = runtime.get(name)
        if (not isinstance(value, dict) or value.get("id") != config.model_id
                or value.get("requested_revision") != config.revision
                or value.get("resolved_revision") not in (None, config.revision)):
            raise ValueError(f"actual runtime {name} checkpoint mismatch")
    if runtime["tokenizer"].get("chat_template_sha256") != adapter.spec.chat_template_sha256:
        raise ValueError("actual tokenizer chat template differs from trained adapter")
    claimed = runtime.get("adapter")
    if condition == "base":
        if claimed is not None:
            raise ValueError("literal pretraining baseline must not load an adapter")
    elif claimed != {"condition": condition, "verified": True, **adapter.provenance()}:
        raise ValueError("actual adapter condition/package/training receipt differs")
    if manifest.get("experiment_condition") != {"condition_version": 1, "name": condition,
                                                  "variants": ["main"]}:
        raise ValueError("explicit experiment condition mismatch")
    fields = ("implementation", "execution_policy", "device", "dtype", "batch_size", "quantization",
              "effective_quantization", "device_map", "model", "tokenizer", "runtime", "native_context_window_tokens")
    if any(name not in runtime for name in fields):
        raise ValueError("incomplete actual runtime provenance")
    return {name: runtime[name] for name in fields}


def _load_arm(directory: Path, trees: tuple, input_files: list, declared: dict[str, dict],
              adapter: Any, condition: str) -> dict[str, Any]:
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"inference directory must be a regular directory: {directory}")
    manifest_path = directory / "run_manifest.json"
    manifest = _json(manifest_path)
    if manifest.get("schema_version") != 2 or manifest.get("variants") != ["main"] or "revalidation" in manifest:
        raise ValueError("comparison requires original main-only schema-version-2 generation")
    config = _config(manifest)
    _sources(manifest)
    runtime = _runtime(manifest, config, adapter, condition)
    predictions, completions = _inventory(directory, manifest, ["main"])
    predicted = _index(predictions, "predictions")
    generated = _index(completions, "completions")
    requested = _index(manifest.get("requests"), "requests")
    expected = {tree.metadata.pair_id for tree in trees}
    if set(predicted) != expected or set(requested) != expected or not set(generated) <= expected:
        raise ValueError("unpaired, missing or unexpected dev requests/predictions/completions")
    if any(type(manifest.get(name)) is not int or manifest[name] != count for name, count in (
            ("n_inputs", len(trees)), ("n_predictions", len(predictions)), ("n_completions", len(completions)))):
        raise ValueError("inference manifest counts mismatch")
    if manifest.get("status_counts") != dict(Counter(row["status"] for row in predictions)):
        raise ValueError("inference status count mismatch")
    source_map = {}
    for row in manifest.get("input_files", []):
        if not isinstance(row, dict) or row.get("pair_id") in source_map:
            raise ValueError("invalid or duplicate input inventory")
        source_map[row.get("pair_id")] = row
    if set(source_map) != expected:
        raise ValueError("inference input identity set differs from fixed dev inputs")
    for row in input_files:
        old = source_map[row["pair_id"]]
        if old.get("sha256") != row["sha256"] or PurePosixPath(old.get("path", "")).name != Path(row["path"]).name:
            raise ValueError("inference input bytes/filename changed")
    effective, details = [], {}
    for tree in trees:
        pair_id = tree.metadata.pair_id
        request, prediction, completion = requested[pair_id], predicted[pair_id], generated.get(pair_id)
        prompt = build_prompt(tree, "main", serialization=config.prompt_serialization)
        if (request.get("prompt_sha256") != prompt.prompt_sha256
                or request.get("template_sha256") != prompt.template_sha256
                or prompt.prompt_sha256 != declared[pair_id]["prompt_sha256"]):
            raise ValueError("request/reviewed-cohort prompt or template changed")
        if (request.get("status") != prediction.get("status") or prediction.get("backend") != "hf"
                or type(request.get("input_tokens")) is not int
                or request["input_tokens"] != declared[pair_id]["input_tokens"]
                or request.get("token_count_method") != "tokenizer"
                or request["input_tokens"] + config.max_new_tokens > config.context_window_tokens):
            raise ValueError("request identity/status/token accounting mismatch")
        # Keep generation failures without text; do not invent completions or drop requests.
        if completion is None:
            if (prediction.get("status") != "error" or not isinstance(request.get("error_type"), str)
                    or not isinstance(request.get("error_message"), str)):
                raise ValueError("missing completion without retained generation error")
            effective.append(prediction)
            details[pair_id] = {"prediction": prediction, "raw_completion_sha256": None,
                                "finish_reason": None, "generation_error": copy.deepcopy(request),
                                "generation_complete": False}
            continue
        text = completion.get("text")
        if (completion.get("backend") != "hf" or completion.get("messages") != prompt.messages
                or completion.get("prompt_sha256") != prompt.prompt_sha256
                or not isinstance(text, str) or completion.get("completion_sha256") != hashlib.sha256(text.encode()).hexdigest()
                or completion.get("response_normalization") != response_normalization(text, config.response_policy)):
            raise ValueError("raw completion text/messages/provenance mismatch")
        for field in ("status", "prompt_sha256", "completion_sha256", "input_tokens", "output_tokens",
                      "token_count_method", "finish_reason"):
            if completion.get(field) != request.get(field):
                raise ValueError(f"completion/request {field} mismatch")
        output_tokens = completion.get("output_tokens")
        if ("metadata_error_fields" in completion or type(output_tokens) is not int
                or not 0 <= output_tokens <= config.max_new_tokens):
            raise ValueError("invalid generation token metadata")
        try:
            reparsed = parse_response(text, prompt, pair_id, "hf", response_policy=config.response_policy)
        except (TypeError, ValueError) as exc:
            reparsed = {"pair_id": pair_id, "model_variant": "main", "predicted_failure_mode": None,
                        "predicted_subtask": None, "explanation": f"Inference rejected ({type(exc).__name__}): {str(exc)[:240]}",
                        "evidence": [], "status": "error", "backend": "hf"}
            if any(row.get("error_type") != type(exc).__name__ or row.get("error_message") != str(exc)[:1000]
                   for row in (completion, request)):
                raise ValueError("saved validation error cannot be reproduced") from exc
        else:
            if any("error_type" in row or "error_message" in row for row in (completion, request)):
                raise ValueError("successful completion has inconsistent error metadata")
        if reparsed != prediction:
            raise ValueError("saved prediction does not reproduce from exact raw completion")
        complete = completion.get("finish_reason") == "eos" and output_tokens > 0
        scored = prediction
        if not complete:
            # A parseable truncated object must not become a successful diagnosis.
            scored = {**prediction, "status": "error", "predicted_failure_mode": None,
                      "predicted_subtask": None, "evidence": []}
        effective.append(scored)
        details[pair_id] = {"prediction": prediction, "scored_status": scored["status"],
                           "raw_completion_sha256": completion["completion_sha256"],
                           "finish_reason": completion.get("finish_reason"), "generation_complete": complete,
                           "error_type": request.get("error_type"), "error_message": request.get("error_message")}
    parsed = parse_prediction_lines(json.dumps(row, allow_nan=False) for row in effective)
    if parsed.invalid:
        raise ValueError("invalid prediction contract in saved generation")
    truth = truth_from_rows(tree.metadata for tree in trees)
    indexed = index_predictions(parsed, expected)
    metrics = evaluate(truth, indexed, EvalConfig(), variants=["main"],
                       views={tree.metadata.pair_id: tree.to_failure_only() for tree in trees})["variants"]["main"]
    return {"manifest": manifest, "manifest_file": fingerprint(manifest_path), "config": config,
            "runtime": runtime, "metrics": metrics, "details": details,
            "sources": [fingerprint(manifest_path), *[fingerprint(directory / name)
                for name in ("main.jsonl", "completions.jsonl")],
                *[fingerprint(Path(row["path"])) for row in input_files]],
            "scored": {row["pair_id"]: row for row in effective}}


def _correct(row: dict, tree: Any) -> dict[str, bool]:
    mode = row["status"] == "ok" and row["predicted_failure_mode"] == tree.metadata.failure_mode.value
    subtask = row["status"] == "ok" and row["predicted_subtask"] == tree.metadata.failed_subtask.value
    return {"mode": mode, "subtask": subtask, "joint": mode and subtask}


def _aggregate(arms: list[dict]) -> dict[str, Any]:
    total = sum(arm["metrics"]["slices"]["all"]["n"] for arm in arms)
    counts = {key: sum(arm["metrics"]["slices"]["all"][key] for arm in arms)
              for key in ("n", "n_ok", "n_abstain", "n_error", "n_invalid", "n_missing")}
    counts.update({name: sum(arm["metrics"]["slices"]["all"][name] *
                             arm["metrics"]["slices"]["all"]["n"] for arm in arms) / total for name in METRICS})
    evidence = {key: sum(arm["metrics"]["evidence"][key] for arm in arms) for key in (
        "n_items", "n_supported", "n_unsupported", "n_unverifiable", "n_records_with_evidence",
        "n_records_with_unsupported", "n_ok_without_evidence")}
    denominator = evidence["n_items"] - evidence["n_unverifiable"]
    evidence["support_rate"] = evidence["n_supported"] / denominator if denominator else None
    return {"diagnosis": counts, "evidence": evidence,
            "n_non_eos_or_generation_errors": sum(not row["generation_complete"]
                for arm in arms for row in arm["details"].values())}


def compare_dpo_pilot(*, before_dir: Path, after_dir: Path, bt_dir: Path, manifest: Path,
                      cohort: Path, adapter_spec: Path, output_dir: Path,
                      pretraining_dir: Path | None = None) -> dict[str, Any]:
    """Verify, pair and score frozen dev generations; publish only after validation."""
    for name in ("before_dir", "after_dir", "bt_dir", "manifest", "cohort", "adapter_spec", "output_dir"):
        if not isinstance(locals()[name], Path):
            raise TypeError(f"{name} must be a Path")
    if output_dir.exists() or output_dir.is_symlink():
        raise ValueError("comparison output directory must be fresh")
    sources = [before_dir, after_dir, bt_dir, manifest, cohort, adapter_spec]
    if pretraining_dir is not None:
        sources.append(pretraining_dir)
    output = output_dir.resolve()
    if any(output == path.resolve() or output in path.resolve().parents
           or (path.is_dir() and path.resolve() in output.parents) for path in sources):
        raise ValueError("comparison output must not overlap inputs")
    dataset = _json(manifest)
    split_index = _split_index(dataset)
    selected = _json(cohort)
    if (selected.get("dataset_manifest_sha256") != fingerprint(manifest)["sha256"]
            or selected.get("synthetic") is not False or selected.get("test_data_used") is not False):
        raise ValueError("cohort must bind the exact original non-synthetic dataset without test data")
    declared, all_selected, train = {}, {}, set()
    for row in selected.get("pairs", []):
        if not isinstance(row, dict):
            raise ValueError("invalid cohort pair")
        key = (row.get("task"), row.get("pair_id"))
        original = split_index.get(key)
        if (key in all_selected or original is None or row.get("split") not in ("train", "dev")
                or row["split"] != original["split"] or row.get("initial_condition_id") != original["initial_condition_id"]
                or not isinstance(row.get("prompt_sha256"), str) or not SHA256.fullmatch(row["prompt_sha256"])
                or type(row.get("input_tokens")) is not int or row["input_tokens"] < 1):
            raise ValueError("cohort identity/split/group/prompt/token binding is invalid")
        all_selected[key] = row
        if row["split"] == "dev":
            declared.setdefault(key[0], {})[key[1]] = row
        else:
            train.add(key)
    if not declared or not train:
        raise ValueError("pilot requires nonempty declared train and dev cohorts")
    if selected.get("counts") != {"train": len(train), "dev": sum(map(len, declared.values()))}:
        raise ValueError("cohort train/dev counts mismatch")
    spec = AdapterSpec.model_validate(_json(adapter_spec))
    lock = _json(ROOT / "configs/tokenizer-llama31.json")
    if (spec.quantization != "bnb_nf4_bf16_v1" or spec.dtype != "bfloat16" or spec.trained_variant != "main"
            or spec.tokenizer_inventory_sha256 != digest(lock["files"])
            or (spec.tokenizer_id, spec.tokenizer_revision) != (lock["model_id"], lock["revision"])):
        raise ValueError("trained adapter does not match pinned NF4/BF16 model/tokenizer")
    adapter = verify_adapter(adapter_spec, expected=spec.compatibility())
    for row in adapter.receipt["selected_records"]:
        key = (row["task"], row["pair_id"])
        original = all_selected.get(key)
        if (original is None or original["split"] != row["split"]
                or original["prompt_sha256"] != row["prompt_sha256"]
                or original["initial_condition_id"] != row["initial_condition_id"]):
            raise ValueError("adapter training/evaluation records drifted outside the frozen reviewed cohort")
    # Ordered preferences can be a subset after honest ties/skips; evaluation still includes every declared dev item.
    arms, per_item, tasks, baseline_checks = {"before": [], "after": []}, [], {}, []
    source_files = [fingerprint(manifest), fingerprint(cohort), fingerprint(adapter_spec)]
    source_files.extend(fingerprint(adapter.root / name) for name in adapter.spec.files)
    common_config = None
    for task, pairs in sorted(declared.items()):
        task_bt = bt_dir / task / "bt"
        if task_bt.is_symlink() or not task_bt.is_dir() or any(path.is_symlink() for path in task_bt.iterdir()):
            raise ValueError("fixed task BT directory must contain regular files")
        trees, input_files = run_llm.load_inputs(task_bt)
        if {tree.metadata.pair_id for tree in trees} != set(pairs) or any(tree.metadata.task.value != task for tree in trees):
            raise ValueError("BT coverage differs from exact declared dev cohort")
        for tree in trees:
            original = split_index[(task, tree.metadata.pair_id)]
            if tree.metadata.failure_mode.value != original["failure_mode"]:
                raise ValueError("dev BT reference labels differ from original dataset manifest")
        before = _load_arm(before_dir / task, trees, input_files, pairs, adapter, "adapter_disabled")
        after = _load_arm(after_dir / task, trees, input_files, pairs, adapter, "adapter_enabled")
        if before["config"] != after["config"] or before["runtime"] != after["runtime"]:
            raise ValueError("before/after configuration or actual runtime drift")
        if common_config is not None and before["config"] != common_config:
            raise ValueError("task inference configurations differ")
        common_config = before["config"]
        if (spec.base_model_id != common_config.model_id or spec.base_revision != common_config.revision
                or spec.prompt_serialization != common_config.prompt_serialization
                or spec.output_protocol != common_config.decoding_constraint
                or spec.response_policy != common_config.response_policy
                or any(build_prompt(tree, "main", serialization=common_config.prompt_serialization).template_sha256
                       != spec.prompt_template_sha256 for tree in trees)):
            raise ValueError("trained adapter compatibility differs from inference prompts/configuration")
        for name, arm in (("before", before), ("after", after)):
            arms[name].append(arm)
            source_files.extend(arm["sources"])
        tasks[task] = {name: {"manifest": arm["manifest_file"], "metrics": arm["metrics"]}
                       for name, arm in (("before", before), ("after", after))}
        if pretraining_dir is not None:
            base = _load_arm(pretraining_dir / task, trees, input_files, pairs, adapter, "base")
            if base["config"] != before["config"] or base["runtime"] != before["runtime"]:
                raise ValueError("pretraining/control configuration or actual runtime drift")
            source_files.extend(base["sources"])
            for tree in trees:
                pair_id = tree.metadata.pair_id
                a, b = base["details"][pair_id], before["details"][pair_id]
                baseline_checks.append({"task": task, "pair_id": pair_id,
                    "prediction_identical": a["prediction"] == b["prediction"],
                    "raw_completion_identical": a["raw_completion_sha256"] == b["raw_completion_sha256"],
                    "both_generation_complete": a["generation_complete"] and b["generation_complete"]})
            tasks[task]["pretraining"] = {"manifest": base["manifest_file"], "metrics": base["metrics"]}
        for tree in trees:
            pair_id = tree.metadata.pair_id
            a, b = before["scored"][pair_id], after["scored"][pair_id]
            ca, cb = _correct(a, tree), _correct(b, tree)
            per_item.append({"task": task, "pair_id": pair_id, "split": "dev",
                "initial_condition_id": pairs[pair_id]["initial_condition_id"], "prompt_sha256": pairs[pair_id]["prompt_sha256"],
                "reference": {"failure_mode": tree.metadata.failure_mode.value, "failed_subtask": tree.metadata.failed_subtask.value},
                "before": {**before["details"][pair_id], "correct": ca},
                "after": {**after["details"][pair_id], "correct": cb},
                "changes": {"status": a["status"] != b["status"], "diagnosis": (
                    a["predicted_failure_mode"], a["predicted_subtask"]) != (b["predicted_failure_mode"], b["predicted_subtask"]),
                    "explanation": a["explanation"] != b["explanation"], "evidence": a["evidence"] != b["evidence"],
                    **{name: ("improved" if not ca[name] and cb[name] else "regressed" if ca[name] and not cb[name] else "unchanged")
                       for name in ca}}})
    summary = {name: _aggregate(value) for name, value in arms.items()}
    delta = {name: summary["after"]["diagnosis"][name] - summary["before"]["diagnosis"][name] for name in METRICS}
    baseline_ok = all(row["prediction_identical"] and row["raw_completion_identical"]
                      and row["both_generation_complete"] for row in baseline_checks)
    generations_ok = all(not arm["n_non_eos_or_generation_errors"] and not arm["diagnosis"]["n_error"]
                         for arm in summary.values())
    unique_sources = {source["path"]: source for source in source_files}
    check_sources(list(unique_sources.values()))
    per_item_text = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in per_item)
    per_item_bytes = per_item_text.encode("utf-8")
    report = {"schema_version": 1, "kind": "paired_small_dpo_pilot", "split": "dev", "test_data_used": False,
        "status": "baseline_drift" if not baseline_ok else "compared" if generations_ok else "compared_with_generation_errors",
        "comparison_valid": baseline_ok, "explanation_quality_improvement_established": False,
        "statistical_improvement_established": False, "n_pairs": len(per_item),
        "n_groups": len({(row["task"], row["initial_condition_id"]) for row in per_item}),
        "inputs": {"dataset_manifest": fingerprint(manifest), "cohort": fingerprint(cohort), "adapter_spec": fingerprint(adapter_spec)},
        "sources": list(unique_sources.values()),
        "artifacts": {"per_item.jsonl": {"sha256": hashlib.sha256(per_item_bytes).hexdigest(),
                                          "size_bytes": len(per_item_bytes), "n_records": len(per_item)}},
        "matched_conditions": {"control": "trained_adapter_loaded_but_disabled", "treatment": "same_trained_adapter_enabled",
            "config_equal": True, "actual_runtime_equal": True, "exact_prompts_and_dev_coverage": True,
            "quantization": "bnb_nf4_bf16_v1", "dtype": "bfloat16", "adapter": adapter.provenance()},
        "pretraining_baseline_check": {"performed": pretraining_dir is not None,
            "identical_and_complete": baseline_ok if baseline_checks else None, "items": baseline_checks},
        "summary": summary, "after_minus_before": delta,
        "paired_changes": {name: dict(Counter(row["changes"][name] for row in per_item)) for name in ("mode", "subtask", "joint")},
        "preference_loss": {"computed": False, "reason": "Generation artifacts do not contain chosen/rejected log probabilities; no loss is inferred from prose or train logs."},
        "tasks": tasks, "limitations": LIMITATIONS}
    output_dir.mkdir(parents=True)
    (output_dir / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (output_dir / "per_item.jsonl").write_bytes(per_item_bytes)
    lines = ["# Small DPO pilot: paired dev observations", "", f"Status: **{report['status']}**. {len(per_item)} dev cases in {report['n_groups']} task/initial-condition groups. Test data used: no.", "",
             "Control: the trained adapter loaded but disabled. Treatment: the same adapter enabled. Both use the same NF4 base, BF16 compute, prompts, tokenizer and generation settings.", "",
             "| Metric | Before | After | Change |", "| --- | ---: | ---: | ---: |"]
    for name in METRICS:
        lines.append(f"| {name} | {summary['before']['diagnosis'][name]:.3f} | {summary['after']['diagnosis'][name]:.3f} | {delta[name]:+.3f} |")
    lines += ["", "All declared dev items remain in the denominator. Non-EOS generations count as errors even if their text parses. Citation support checks retained failure observations; it does not establish causal explanation correctness.", "",
              "Literal pretraining baseline check: " + ("not supplied." if not baseline_checks else "identical predictions and completion bytes." if baseline_ok else "**FAILED: baseline drift or incomplete generation; interpret no change as a clean training effect.**"), "",
              "Paired joint diagnosis transitions: " + json.dumps(report["paired_changes"]["joint"], sort_keys=True) + ".", "",
              "Preference loss: not computed from generation artifacts. Explanation quality still requires blinded review; no statistical improvement is established.", "", *["- " + note for note in LIMITATIONS], ""]
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before-dir", "after-dir", "bt-dir", "manifest", "cohort", "adapter-spec", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--pretraining-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        report = compare_dpo_pilot(**vars(args))
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"status": report["status"], "n_pairs": report["n_pairs"],
                      "after_minus_before": report["after_minus_before"]}, allow_nan=False))
    return 0 if report["status"] == "compared" else 1


if __name__ == "__main__":
    raise SystemExit(main())
