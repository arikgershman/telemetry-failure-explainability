#!/usr/bin/env python
"""Verify an R11 Alienware rollout return on CPU, score 24-case dev Base vs R09,
and build the standalone Round-2 HTML correction review packet (24 new train + 4 new dev).

No CUDA runtime is initialized, no retraining occurs, and test data is never accessed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tarfile
import tempfile
from typing import Any
import zipfile

if __name__ == "__main__":
    sys.dont_write_bytecode = True

from telemetry_reasoning.eval.contracts import index_predictions, parse_prediction_lines
from telemetry_reasoning.eval.metrics import EvalConfig, evaluate, truth_from_rows
from telemetry_reasoning.eval.review import check_sources, fingerprint, loads, read_jsonl
from telemetry_reasoning.experiments import load_cpu_tokenizer
from telemetry_reasoning.models import training_qualification as qualification
from telemetry_reasoning.models.adapters import AdapterSpec, verify_adapter
from telemetry_reasoning.models.llm import LLMConfig, parse_response, response_normalization
from telemetry_reasoning.models.preference_review import export_preference_packet
from telemetry_reasoning.models.prompts import build_prompt
from telemetry_reasoning.models.revalidation import _inventory as _arm_inventory
from telemetry_reasoning.models.review_candidates import prepare_candidates
from telemetry_reasoning.models.training_data import _bt_path, _split_index
from telemetry_reasoning.schemas import PairedBehaviorTree

try:
    from render_review_ui import render_review_ui
except ModuleNotFoundError:
    from scripts.render_review_ui import render_review_ui


ROOT = Path(__file__).resolve().parents[1]
TASKS = ("pick_up_object", "transport_object")
METRICS = ("failure_mode_accuracy", "failed_subtask_accuracy", "joint_accuracy", "coverage",
           "abstain_rate", "error_rate")
ALLOCATOR_ENV = {
    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    "PYTORCH_CUDA_ALLOC_CONF": None,
    "PYTORCH_NO_CUDA_MEMORY_CACHING": None,
}


def _json(path: Path) -> dict[str, Any]:
    fingerprint(path)
    value = loads(Path(path).read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _script(name: str, root: Path = ROOT) -> Any:
    path = Path(root) / "scripts" / name
    spec = importlib.util.spec_from_file_location("_r11_build_" + Path(name).stem, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load script {path}")
    module = importlib.util.module_from_spec(spec)
    old_dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
        sys.dont_write_bytecode = old_dont_write
    return module


def _same_file(recorded: Any, local: Path, what: str) -> None:
    current = fingerprint(local)
    if not isinstance(recorded, dict) or any(recorded.get(key) != current[key] for key in ("sha256", "size_bytes")):
        raise ValueError(what + " file hash/size mismatch")


def _load_and_verify_arm(
    directory: Path,
    bt_dir: Path,
    expected_rows: list[dict[str, Any]],
    adapter: Any,
    condition: str,
    *,
    bt_subdir: str = "bt",
) -> dict[str, Any]:
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"missing inference arm directory: {directory}")
    manifest_path = directory / "run_manifest.json"
    manifest = _json(manifest_path)
    if manifest.get("schema_version") != 2 or manifest.get("variants") != ["main"]:
        raise ValueError(f"expected main-only schema v2 manifest: {manifest_path}")
    cfg = LLMConfig.model_validate(manifest["config"])
    runtime = manifest.get("backend_provenance") or {}
    if (manifest.get("backend") != "hf" or manifest.get("synthetic") is not False
            or runtime.get("weights_loaded") is not True or runtime.get("tokenizer_loaded") is not True):
        raise ValueError(f"HF weights/tokenizer did not load cleanly: {manifest_path}")
    placement = runtime.get("device_placement")
    if not isinstance(placement, dict) or placement.get("validated") is not True:
        raise ValueError(f"device placement not validated: {manifest_path}")
    if runtime.get("effective_quantization") != {
        "load_in_4bit": True, "quant_type": "nf4", "use_double_quant": True, "compute_dtype": "bfloat16",
    }:
        raise ValueError(f"expected NF4/BF16 effective quantization: {manifest_path}")
    if runtime.get("adapter") != {"condition": condition, "verified": True, **adapter.provenance()}:
        raise ValueError(f"adapter provenance or condition mismatch ({condition}): {manifest_path}")
    if manifest.get("experiment_condition") != {"condition_version": 1, "name": condition, "variants": ["main"]}:
        raise ValueError(f"experiment_condition mismatch ({condition}): {manifest_path}")

    predictions, completions = _arm_inventory(directory, manifest, ["main"])
    pred_map = {row["pair_id"]: row for row in predictions}
    comp_map = {row["pair_id"]: row for row in completions}
    req_map = {row["pair_id"]: row for row in manifest.get("requests", [])}
    expected_ids = {row["pair_id"] for row in expected_rows}
    if set(pred_map) != expected_ids or set(req_map) != expected_ids or not set(comp_map) <= expected_ids:
        raise ValueError(f"request/prediction/completion coverage mismatch in {directory}")

    trees: list[PairedBehaviorTree] = []
    effective: list[dict[str, Any]] = []
    details: dict[str, dict[str, Any]] = {}
    for row in sorted(expected_rows, key=lambda r: r["pair_id"]):
        pid = row["pair_id"]
        bt_path = _bt_path(bt_dir, row["task"], pid, bt_subdir)
        tree = PairedBehaviorTree.model_validate_json(bt_path.read_bytes())
        trees.append(tree)
        prompt = build_prompt(tree, "main", serialization=cfg.prompt_serialization)
        req, pred, comp = req_map[pid], pred_map[pid], comp_map.get(pid)
        if req.get("prompt_sha256") != prompt.prompt_sha256 or prompt.prompt_sha256 != row["prompt_sha256"]:
            raise ValueError(f"prompt hash drift for {row['task']}/{pid}")
        if req.get("input_tokens") != row["input_tokens"] or req.get("token_count_method") != "tokenizer":
            raise ValueError(f"token count mismatch for {row['task']}/{pid}")
        if comp is None:
            if pred.get("status") != "error":
                raise ValueError(f"missing completion for non-error prediction: {row['task']}/{pid}")
            effective.append(pred)
            details[pid] = {
                "prediction": pred, "scored_status": "error", "raw_completion_sha256": None,
                "finish_reason": None, "generation_complete": False,
                "error_type": req.get("error_type"), "error_message": req.get("error_message"),
            }
            continue
        text = comp.get("text")
        if (not isinstance(text, str)
                or comp.get("completion_sha256") != hashlib.sha256(text.encode("utf-8")).hexdigest()
                or comp.get("messages") != prompt.messages
                or comp.get("prompt_sha256") != prompt.prompt_sha256
                or comp.get("response_normalization") != response_normalization(text, cfg.response_policy)):
            raise ValueError(f"completion text/messages/hash mismatch: {row['task']}/{pid}")
        try:
            reparsed = parse_response(text, prompt, pid, "hf", response_policy=cfg.response_policy)
        except (TypeError, ValueError) as exc:
            reparsed = {
                "pair_id": pid, "model_variant": "main", "predicted_failure_mode": None,
                "predicted_subtask": None, "explanation": f"Inference rejected ({type(exc).__name__}): {str(exc)[:240]}",
                "evidence": [], "status": "error", "backend": "hf",
            }
        if reparsed != pred:
            raise ValueError(f"saved prediction does not reproduce from raw completion: {row['task']}/{pid}")
        complete = comp.get("finish_reason") == "eos" and type(comp.get("output_tokens")) is int and comp["output_tokens"] > 0
        scored = pred if complete else {
            **pred, "status": "error", "predicted_failure_mode": None, "predicted_subtask": None, "evidence": [],
        }
        effective.append(scored)
        details[pid] = {
            "prediction": pred, "scored_status": scored["status"],
            "raw_completion_sha256": comp["completion_sha256"],
            "finish_reason": comp.get("finish_reason"), "generation_complete": complete,
            "output_tokens": comp.get("output_tokens"),
            "error_type": req.get("error_type"), "error_message": req.get("error_message"),
        }

    parsed = parse_prediction_lines(json.dumps(r, allow_nan=False) for r in effective)
    if parsed.invalid:
        raise ValueError(f"invalid prediction contract in {directory}")
    truth = truth_from_rows(tree.metadata for tree in trees)
    indexed = index_predictions(parsed, expected_ids)
    metrics = evaluate(
        truth, indexed, EvalConfig(), variants=["main"],
        views={tree.metadata.pair_id: tree.to_failure_only() for tree in trees},
    )["variants"]["main"]
    return {
        "manifest": manifest,
        "manifest_file": fingerprint(manifest_path),
        "config": cfg,
        "metrics": metrics,
        "details": details,
        "scored": {r["pair_id"]: r for r in effective},
        "trees": {t.metadata.pair_id: t for t in trees},
    }


def _correct(row: dict[str, Any], tree: PairedBehaviorTree) -> dict[str, bool]:
    mode = row["status"] == "ok" and row["predicted_failure_mode"] == tree.metadata.failure_mode.value
    subtask = row["status"] == "ok" and row["predicted_subtask"] == tree.metadata.failed_subtask.value
    return {"mode": mode, "subtask": subtask, "joint": mode and subtask}


def _aggregate_arms(arms: list[dict[str, Any]]) -> dict[str, Any]:
    total = sum(arm["metrics"]["slices"]["all"]["n"] for arm in arms)
    counts = {
        key: sum(arm["metrics"]["slices"]["all"][key] for arm in arms)
        for key in ("n", "n_ok", "n_abstain", "n_error", "n_invalid", "n_missing")
    }
    counts.update({
        name: sum(arm["metrics"]["slices"]["all"][name] * arm["metrics"]["slices"]["all"]["n"] for arm in arms) / total
        for name in METRICS
    })
    evidence = {
        key: sum(arm["metrics"]["evidence"][key] for arm in arms)
        for key in ("n_items", "n_supported", "n_unsupported", "n_unverifiable",
                    "n_records_with_evidence", "n_records_with_unsupported", "n_ok_without_evidence")
    }
    denom = evidence["n_items"] - evidence["n_unverifiable"]
    evidence["support_rate"] = evidence["n_supported"] / denom if denom else None
    return {
        "diagnosis": counts,
        "evidence": evidence,
        "n_non_eos_or_generation_errors": sum(
            not row["generation_complete"] for arm in arms for row in arm["details"].values()
        ),
    }


def _weighted_summary(per_item: list[dict[str, Any]], arm_key: str) -> dict[str, Any]:
    """Compute multiplicity-weighted summary across all 48 fitting dev pairs represented by the 24 unique prompts."""
    total_w = sum(row["multiplicity"] for row in per_item)
    ok_w = sum(row["multiplicity"] for row in per_item if row[arm_key]["scored_status"] == "ok")
    abstain_w = sum(row["multiplicity"] for row in per_item if row[arm_key]["scored_status"] == "abstain")
    error_w = sum(row["multiplicity"] for row in per_item if row[arm_key]["scored_status"] == "error")
    mode_w = sum(row["multiplicity"] for row in per_item if row[arm_key]["correct"]["mode"])
    sub_w = sum(row["multiplicity"] for row in per_item if row[arm_key]["correct"]["subtask"])
    joint_w = sum(row["multiplicity"] for row in per_item if row[arm_key]["correct"]["joint"])
    return {
        "n_weighted_pairs": total_w,
        "failure_mode_accuracy": mode_w / total_w,
        "failed_subtask_accuracy": sub_w / total_w,
        "joint_accuracy": joint_w / total_w,
        "coverage": ok_w / total_w,
        "abstain_rate": abstain_w / total_w,
        "error_rate": error_w / total_w,
    }


def _per_cell_summary(per_item: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    cells: dict[str, list[dict[str, Any]]] = {}
    for row in per_item:
        cell = f"{row['task']}:{row['reference']['failure_mode']}"
        cells.setdefault(cell, []).append(row)
    out: dict[str, dict[str, Any]] = {}
    for cell, items in sorted(cells.items()):
        n = len(items)
        out[cell] = {
            "n_unique": n,
            "before_joint": sum(r["before"]["correct"]["joint"] for r in items) / n,
            "after_joint": sum(r["after"]["correct"]["joint"] for r in items) / n,
            "before_mode": sum(r["before"]["correct"]["mode"] for r in items) / n,
            "after_mode": sum(r["after"]["correct"]["mode"] for r in items) / n,
            "before_abstain": sum(r["before"]["scored_status"] == "abstain" for r in items) / n,
            "after_abstain": sum(r["after"]["scored_status"] == "abstain" for r in items) / n,
            "improved_joint": sum(r["changes"]["joint"] == "improved" for r in items),
            "regressed_joint": sum(r["changes"]["joint"] == "regressed" for r in items),
        }
    return out


def verify_and_build(
    *,
    job_root: Path,
    results: Path,
    bt_dir: Path,
    manifest_path: Path,
    tokenizer_dir: Path,
    review_guidance: Path,
    output_dir: Path,
    return_archive: Path | None = None,
    r10_results: Path | None = None,
    bt_subdir: str = "enriched-bt",
) -> dict[str, Any]:
    job = Path(job_root).resolve()
    results_dir = Path(results).resolve()
    bt_root = Path(bt_dir).resolve()
    manifest_file = Path(manifest_path).resolve()
    tok_dir = Path(tokenizer_dir).resolve()
    guidance_file = Path(review_guidance).resolve()
    output = Path(output_dir)

    if output.exists() or output.is_symlink():
        raise ValueError("output directory must be absent")
    resolved_out = output.resolve()
    for immutable in (job, results_dir, bt_root):
        if resolved_out == immutable or resolved_out.is_relative_to(immutable) or immutable.is_relative_to(resolved_out):
            raise ValueError("output directory must be separate from immutable job/results/BT inputs")

    # 1. Verify immutable R11 payload and return archive.
    prep_mod = _script("prepare_round2_rollout.py", job / "source")
    exec_mod = _script("execute_round2_rollout.py", job / "source")
    eval_verify_mod = _script("verify_dpo_eval.py", ROOT)

    payload_info = prep_mod.verify_payload(job)
    archive_info = eval_verify_mod.verify_archive(return_archive, results_dir) if return_archive else None

    runner = _json(results_dir / "runner_exit.json")
    if (runner.get("input_hash_recheck_exit_code") != 0
            or runner.get("hard_limit_seconds") != 5400
            or type(runner.get("script_exit_code")) is not int):
        raise ValueError("runner input hash recheck failed or exit/timeout contract differs")

    pipeline = _json(results_dir / "rollout_run.json")
    exited = _json(results_dir / "rollout_exit.json")
    if (exited.get("log_exit_code") != 0
            or exited.get("rollout_exit_code") != runner["script_exit_code"]
            or pipeline.get("kind") != "round2_on_policy_rollout_and_dev_eval"
            or pipeline.get("retraining_performed") is not False
            or pipeline.get("test_data_used") is not False):
        raise ValueError("rollout execution receipts disagree or violated constraints")

    plan = exec_mod.build_plan(job)
    stages = pipeline.get("stages", [])
    if len(stages) != len(plan) or pipeline.get("status") not in ("completed", "completed_with_generation_errors"):
        raise ValueError(f"rollout did not complete all {len(plan)} stages (status={pipeline.get('status')})")
    for event, expected in zip(stages, plan):
        if (event.get("name") != expected["name"]
                or event.get("exit_code") not in expected["allowed_exit_codes"]
                or event.get("timeout_seconds") != expected["timeout_seconds"]):
            raise ValueError(f"stage mismatch or failure at {expected['name']}")
        _same_file(event.get("log"), results_dir / (event["name"] + ".log"), f"stage log {event['name']}")

    exec_mod.validate_kernel(results_dir / "kernel-report.json")
    _same_file(pipeline.get("kernel_report"), results_dir / "kernel-report.json", "kernel report")
    env = _json(results_dir / "environment.json")
    if (env.get("allocator", {}).get("effective") != ALLOCATOR_ENV
            or env.get("package_versions") != qualification.QLORA_PINS
            or env.get("package_installation") != "not_attempted"):
        raise ValueError("runner environment differs from reused pinned allocator/runtime")

    spec_path = job / "inputs/adapter/adapter_spec.json"
    spec = AdapterSpec.model_validate(_json(spec_path))
    adapter = verify_adapter(spec_path, expected=spec.compatibility())
    if pipeline.get("adapter") != adapter.provenance():
        raise ValueError("recorded adapter provenance differs from transferred adapter")

    # Confirm supplied dataset manifest matches the job's frozen dataset manifest.
    if fingerprint(manifest_file)["sha256"] != fingerprint(job / "inputs/dataset_manifest.json")["sha256"]:
        raise ValueError("local dataset manifest differs from the frozen R11 job manifest")

    cohort = _json(job / "inputs/rollout_cohort.json")
    dataset = _json(manifest_file)
    split_index = _split_index(dataset)
    equiv_map = {(e["task"], e["canonical_pair_id"]): e for e in cohort["dev_prompt_equivalence"]}

    # 2. Verify all 6 inference arms (train-rollout, dev-control, dev-after x 2 tasks).
    train_arms: dict[str, dict[str, Any]] = {}
    dev_before_arms: dict[str, dict[str, Any]] = {}
    dev_after_arms: dict[str, dict[str, Any]] = {}
    for task in TASKS:
        train_rows = [r for r in cohort["train_rollout_pairs"] if r["task"] == task]
        dev_rows = [r for r in cohort["dev_eval_pairs"] if r["task"] == task]
        train_arms[task] = _load_and_verify_arm(
            results_dir / "train-rollout" / task,
            job / "inputs/train-rollout",
            train_rows,
            adapter,
            "adapter_enabled",
            bt_subdir="bt",
        )
        dev_before_arms[task] = _load_and_verify_arm(
            results_dir / "dev-control" / task,
            job / "inputs/dev-eval",
            dev_rows,
            adapter,
            "adapter_disabled",
            bt_subdir="bt",
        )
        dev_after_arms[task] = _load_and_verify_arm(
            results_dir / "dev-after" / task,
            job / "inputs/dev-eval",
            dev_rows,
            adapter,
            "adapter_enabled",
            bt_subdir="bt",
        )

    # 3. Score 24-case dev Base (control) vs R09 (after).
    per_item: list[dict[str, Any]] = []
    for task in TASKS:
        dev_rows = sorted((r for r in cohort["dev_eval_pairs"] if r["task"] == task), key=lambda r: r["pair_id"])
        before, after = dev_before_arms[task], dev_after_arms[task]
        for row in dev_rows:
            pid = row["pair_id"]
            tree = before["trees"][pid]
            a, b = before["scored"][pid], after["scored"][pid]
            ca, cb = _correct(a, tree), _correct(b, tree)
            eq = equiv_map[(task, pid)]
            per_item.append({
                "task": task,
                "pair_id": pid,
                "split": "dev",
                "initial_condition_id": row["initial_condition_id"],
                "in_r09_dev": row.get("in_r09_dev", False),
                "multiplicity": eq["multiplicity"],
                "equivalent_pair_ids": eq["equivalent_pair_ids"],
                "prompt_sha256": row["prompt_sha256"],
                "reference": {
                    "failure_mode": tree.metadata.failure_mode.value,
                    "failed_subtask": tree.metadata.failed_subtask.value,
                },
                "before": {**before["details"][pid], "correct": ca},
                "after": {**after["details"][pid], "correct": cb},
                "changes": {
                    "status": a["status"] != b["status"],
                    "diagnosis": (a["predicted_failure_mode"], a["predicted_subtask"]) != (
                        b["predicted_failure_mode"], b["predicted_subtask"],
                    ),
                    "explanation": a["explanation"] != b["explanation"],
                    "evidence": a["evidence"] != b["evidence"],
                    **{
                        name: (
                            "improved" if not ca[name] and cb[name]
                            else "regressed" if ca[name] and not cb[name]
                            else "unchanged"
                        )
                        for name in ca
                    },
                },
            })

    summary = {
        "before": _aggregate_arms(list(dev_before_arms.values())),
        "after": _aggregate_arms(list(dev_after_arms.values())),
    }
    delta = {name: summary["after"]["diagnosis"][name] - summary["before"]["diagnosis"][name] for name in METRICS}
    weighted_before = _weighted_summary(per_item, "before")
    weighted_after = _weighted_summary(per_item, "after")
    per_cell = _per_cell_summary(per_item)

    # Optional cross-check of the 4 R10 overlap cases against R10 results.
    r10_overlap_check: dict[str, Any] | None = None
    if r10_results is not None:
        r10_dir = Path(r10_results).resolve()
        checks = []
        for arm_r11, arm_r10 in (("dev-control", "control"), ("dev-after", "after")):
            for task in TASKS:
                r10_comps = {r["pair_id"]: r for r in read_jsonl(r10_dir / arm_r10 / task / "completions.jsonl")}
                r11_comps = {r["pair_id"]: r for r in read_jsonl(results_dir / arm_r11 / task / "completions.jsonl")}
                for pid, r10_row in sorted(r10_comps.items()):
                    r11_row = r11_comps.get(pid)
                    checks.append({
                        "arm": arm_r11, "task": task, "pair_id": pid,
                        "completion_sha256_identical": (
                            r11_row is not None and r11_row.get("completion_sha256") == r10_row.get("completion_sha256")
                        ),
                    })
        r10_overlap_check = {
            "performed": True,
            "all_identical": all(c["completion_sha256_identical"] for c in checks),
            "items": checks,
        }

    # 4. Prepare the 28-item Round-2 correction review packet (24 new train + 4 new dev, all on-policy R09 NF4).
    guidance_fp = fingerprint(guidance_file)
    guidance_text = guidance_file.read_text(encoding="utf-8")
    if not guidance_text.strip():
        raise ValueError("review guidance must be nonempty")

    review_pairs: list[dict[str, Any]] = []
    source_records: list[dict[str, Any]] = []
    for row in cohort["train_rollout_pairs"]:
        task, pid = row["task"], row["pair_id"]
        det = train_arms[task]["details"][pid]
        if not det["generation_complete"] or det["scored_status"] not in ("ok", "abstain"):
            raise ValueError(f"train rollout {task}/{pid} did not produce a usable ok/abstain EOS completion")
        review_pairs.append({
            "task": task, "pair_id": pid, "split": "train",
            "initial_condition_id": str(row["initial_condition_id"]),
            "input_tokens": row["input_tokens"], "prompt_sha256": row["prompt_sha256"],
        })
        source_records.append({
            "task": task, "pair_id": pid, "split": "train",
            "initial_condition_id": str(row["initial_condition_id"]),
            "prompt_sha256": row["prompt_sha256"],
            "completion_sha256": det["raw_completion_sha256"],
            "status": det["scored_status"],
            "prediction_file": str((results_dir / "train-rollout" / task / "main.jsonl").resolve()),
            "run_file": str((results_dir / "train-rollout" / task / "run_manifest.json").resolve()),
        })

    for row in cohort["dev_review_pairs"]:
        task, pid = row["task"], row["pair_id"]
        det = dev_after_arms[task]["details"][pid]
        if not det["generation_complete"] or det["scored_status"] not in ("ok", "abstain"):
            raise ValueError(f"dev rollout {task}/{pid} did not produce a usable ok/abstain EOS completion")
        review_pairs.append({
            "task": task, "pair_id": pid, "split": "dev",
            "initial_condition_id": str(row["initial_condition_id"]),
            "input_tokens": row["input_tokens"], "prompt_sha256": row["prompt_sha256"],
        })
        source_records.append({
            "task": task, "pair_id": pid, "split": "dev",
            "initial_condition_id": str(row["initial_condition_id"]),
            "prompt_sha256": row["prompt_sha256"],
            "completion_sha256": det["raw_completion_sha256"],
            "status": det["scored_status"],
            "prediction_file": str((results_dir / "dev-after" / task / "main.jsonl").resolve()),
            "run_file": str((results_dir / "dev-after" / task / "run_manifest.json").resolve()),
        })

    group_coverage = []
    for task, condition in sorted({(r["task"], r["initial_condition_id"]) for r in review_pairs}):
        members = {pid for (t, pid), v in split_index.items() if t == task and v["initial_condition_id"] == condition}
        included = {r["pair_id"] for r in review_pairs if r["task"] == task and r["initial_condition_id"] == condition}
        split = next(r["split"] for r in review_pairs if r["task"] == task and r["initial_condition_id"] == condition)
        group_coverage.append({
            "task": task, "initial_condition_id": condition, "split": split,
            "total_pairs": len(members), "selected_pairs": len(included),
            "complete": members == included, "excluded_pair_ids": sorted(members - included),
        })

    review_counts = dict(Counter(r["split"] for r in review_pairs))
    review_cohort = {
        "schema_version": 1,
        "kind": "prospective_preference_cohort",
        "dataset_manifest_sha256": fingerprint(manifest_file)["sha256"],
        "scope": "fitting_pairs_within_existing_train_dev_groups",
        "synthetic": False,
        "human_review_complete": False,
        "gpu_training_qualified": False,
        "test_data_used": False,
        "context_tokens": cohort["context_tokens"],
        "reserved_output_tokens": cohort["reserved_output_tokens"],
        "selection_policy": cohort["selection_policy"],
        "counts": review_counts,
        "groups": group_coverage,
        "pairs": review_pairs,
        "parent_rollout_cohort": fingerprint(job / "inputs/rollout_cohort.json"),
        "source_adapter": adapter.provenance(),
        "review_protocol_status": "ready_for_preference_annotation",
        "review_guidance": guidance_fp,
    }

    # 5. Publish dev-comparison + review-packet + verification.json at final paths so
    # packet_manifest.json source bindings remain valid for verify_packet() and import;
    # remove output cleanly if anything fails during publication.
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()
    try:
        # 5a. Write 24-case dev comparison artifacts.
        dev_comp_dir = output / "dev-comparison"
        dev_comp_dir.mkdir(parents=True)
        per_item_bytes = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in per_item).encode("utf-8")
        (dev_comp_dir / "per_item.jsonl").write_bytes(per_item_bytes)
        dev_comparison = {
            "schema_version": 1,
            "kind": "round2_24case_dev_before_after_comparison",
            "split": "dev",
            "test_data_used": False,
            "n_unique_dev_prompts": len(per_item),
            "n_equivalent_fitting_dev_pairs": sum(r["multiplicity"] for r in per_item),
            "adapter": adapter.provenance(),
            "r10_overlap_reproducibility": r10_overlap_check,
            "summary_unique_24": summary,
            "after_minus_before_unique_24": delta,
            "summary_weighted_48": {"before": weighted_before, "after": weighted_after},
            "per_cell_unique_24": per_cell,
            "paired_changes_unique_24": {
                name: dict(Counter(r["changes"][name] for r in per_item))
                for name in ("mode", "subtask", "joint")
            },
            "tasks": {
                task: {
                    "before": {"manifest": dev_before_arms[task]["manifest_file"], "metrics": dev_before_arms[task]["metrics"]},
                    "after": {"manifest": dev_after_arms[task]["manifest_file"], "metrics": dev_after_arms[task]["metrics"]},
                }
                for task in TASKS
            },
            "artifacts": {
                "per_item.jsonl": {
                    "sha256": hashlib.sha256(per_item_bytes).hexdigest(),
                    "size_bytes": len(per_item_bytes),
                    "n_records": len(per_item),
                },
            },
        }
        _write_json(dev_comp_dir / "comparison.json", dev_comparison)

        md_lines = [
            "# R11: 24-Case Unique Fitting Dev Evaluation (Pre-DPO Base vs R09 DPO)",
            "",
            f"Evaluated **{len(per_item)} unique fitting dev prompts** (representing **{sum(r['multiplicity'] for r in per_item)}** of 100 dev pairs fitting ≤ 49,152 tokens). Test data used: no.",
            "",
            "## Aggregate Metrics (Unique Dev Prompts, n = 24)",
            "",
            "| Metric | Pre-DPO (`dev-control`) | Post-DPO R09 (`dev-after`) | Change |",
            "| --- | ---: | ---: | ---: |",
        ]
        for name in METRICS:
            md_lines.append(
                f"| {name} | {summary['before']['diagnosis'][name]:.3f} | {summary['after']['diagnosis'][name]:.3f} | {delta[name]:+.3f} |"
            )
        md_lines += [
            "",
            f"Paired joint diagnosis transitions (n = {len(per_item)}): `{json.dumps(dev_comparison['paired_changes_unique_24']['joint'], sort_keys=True)}`.",
            f"Weighted full-fitting-dev joint accuracy (n = {weighted_before['n_weighted_pairs']}): before `{weighted_before['joint_accuracy']:.3f}` -> after `{weighted_after['joint_accuracy']:.3f}`.",
            "",
            "## Per-Mode Breakdown (Unique Dev Prompts)",
            "",
            "| Task : Failure Mode | n | Joint Before | Joint After | Abstain Before | Abstain After | Improved / Regressed |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for cell, stats in per_cell.items():
            md_lines.append(
                f"| `{cell}` | {stats['n_unique']} | {stats['before_joint']:.3f} | {stats['after_joint']:.3f} "
                f"| {stats['before_abstain']:.3f} | {stats['after_abstain']:.3f} "
                f"| +{stats['improved_joint']} / -{stats['regressed_joint']} |"
            )
        if r10_overlap_check is not None:
            md_lines += [
                "",
                f"R10 4-case overlap reproducibility check: **{'IDENTICAL' if r10_overlap_check['all_identical'] else 'DRIFT DETECTED'}**.",
            ]
        md_lines.append("")
        (dev_comp_dir / "report.md").write_text("\n".join(md_lines), encoding="utf-8")

        # 5b. Build the Round-2 correction review packet using exact production APIs.
        pkt_root = output / "review-packet"
        pkt_root.mkdir(parents=True)
        (pkt_root / "REVIEW_INSTRUCTIONS.md").write_text(guidance_text, encoding="utf-8")
        _write_json(pkt_root / "cohort.json", review_cohort)
        cohort_fp = fingerprint(pkt_root / "cohort.json")
        _write_json(pkt_root / "source-index.json", {
            "status": "verified_actual_model_candidate_sources",
            "count": len(source_records),
            "counts_by_split": review_counts,
            "records": source_records,
            "source_adapter": adapter.provenance(),
            "source_cohort": {"sha256": cohort_fp["sha256"], "size_bytes": cohort_fp["size_bytes"]},
        })
        prepare_candidates(
            pkt_root / "source-index.json",
            pkt_root / "cohort.json",
            manifest_file,
            bt_root,
            pkt_root / "candidate-preparation",
            bt_subdir=bt_subdir,
            review_mode="correction",
        )
        scope = (
            f"Round-2 on-policy R09 NF4 correction DPO expansion (24 new train + 4 new dev); "
            f"review guide {guidance_fp['sha256']}. Original train/dev groups retained."
        )
        pkt_manifest = export_preference_packet(
            bt_root,
            pkt_root / "candidate-preparation/candidates.jsonl",
            manifest_file,
            pkt_root / "packet",
            scope=scope,
            cohort=pkt_root / "cohort.json",
            bt_subdir=bt_subdir,
            prompt_serialization="telemetry_columnar_v1",
            review_mode="correction",
            include_reference_labels=True,
        )

        # Exact locked tokenizer audit for all 28 source responses.
        tokenizer, lock = load_cpu_tokenizer(tok_dir)
        declarations = {(r["task"], r["pair_id"]): r for r in review_pairs}
        private = {r["item_id"]: r for r in read_jsonl(pkt_root / "packet/private_key.jsonl")}
        tok_audit = []
        for item in read_jsonl(pkt_root / "packet/blinded.jsonl"):
            key = private[item["item_id"]]
            decl = declarations[(key["task"], key["pair_id"])]
            prompt_text = tokenizer.apply_chat_template(item["messages"], tokenize=False, add_generation_prompt=True)
            ids = list(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
            resp = item["candidates"][0]["response"]
            wire = json.dumps(
                {name: resp[name] for name in ("predicted_failure_mode", "predicted_subtask", "explanation", "evidence", "status")},
                ensure_ascii=False, separators=(",", ":"), allow_nan=False,
            )
            full = tokenizer.apply_chat_template(
                item["messages"] + [{"role": "assistant", "content": wire}],
                tokenize=False, add_generation_prompt=False,
            )
            full_ids = list(tokenizer(full, add_special_tokens=False)["input_ids"])
            if (len(ids) != decl["input_tokens"] or not ids or full_ids[:len(ids)] != ids
                    or len(full_ids) <= len(ids) or full_ids[-1] != tokenizer.eos_token_id
                    or len(full_ids) > cohort["context_tokens"]
                    or len(ids) + cohort["reserved_output_tokens"] > cohort["context_tokens"]):
                raise ValueError(f"exact token/prefix/EOS/budget audit failed for {item['item_id']}")
            tok_audit.append({
                "item_id": item["item_id"], "split": key["split"], "task": key["task"],
                "prompt_tokens": len(ids), "actual_completion_tokens_with_eos": len(full_ids) - len(ids),
                "actual_total_tokens": len(full_ids),
                "prompt_plus_reserved_output_tokens": len(ids) + cohort["reserved_output_tokens"],
                "exact_prompt_prefix": True, "rendered_eos": True,
            })
        _write_json(pkt_root / "token-audit.json", {
            "tokenizer_lock": lock,
            "items": tok_audit,
            "truncation": False,
            "reviewed_sequences_audited": False,
            "scope": "Actual on-policy R09 NF4 responses; all human corrections require a fresh complete-pair audit.",
        })

        render_review_ui(
            packet_dir=pkt_root / "packet",
            output_dir=pkt_root / "workbooks",
            instructions=guidance_text,
        )
        completed_dir = pkt_root / "completed-reviews"
        completed_dir.mkdir()
        (completed_dir / "README.txt").write_text(
            "Save downloaded Round-2 decisions JSONL files here. Keep Round-1 R09 decisions in their original folder; "
            "both rounds will be combined cleanly during Round-2 DPO finalization.\n",
            encoding="utf-8",
        )
        packet_id_text = pkt_manifest["packet_id"] + "\n"
        zip_path = pkt_root / "reviewer-packet.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.write(pkt_root / "workbooks/workbook.html", "workbook.html")
            archive.write(pkt_root / "workbooks/workbook.md", "workbook.md")
            archive.write(pkt_root / "REVIEW_INSTRUCTIONS.md", "REVIEW_INSTRUCTIONS.md")
            archive.write(completed_dir / "README.txt", "completed-reviews/README.txt")
            archive.writestr("packet_id.txt", packet_id_text)
        zip_fp = fingerprint(zip_path)
        (pkt_root / "reviewer-packet.zip.sha256").write_text(
            f"{zip_fp['sha256']}  {zip_path.name}\n", encoding="utf-8",
        )

        # Record train rollout status summary (how many ok vs abstain C1 candidates!).
        train_c1_statuses = dict(Counter(r["status"] for r in source_records if r["split"] == "train"))
        dev_c1_statuses = dict(Counter(r["status"] for r in source_records if r["split"] == "dev"))

        _write_json(pkt_root / "preparation.json", {
            "schema_version": 1,
            "status": "ready_for_preference_annotation",
            "packet_id": pkt_manifest["packet_id"],
            "counts": review_counts,
            "train_c1_statuses": train_c1_statuses,
            "dev_c1_statuses": dev_c1_statuses,
            "human_decisions": 0,
            "training_eligible": False,
            "test_data_used": False,
            "maximum_prompt_plus_reserve": max(r["prompt_plus_reserved_output_tokens"] for r in tok_audit),
            "reviewer_zip": {"sha256": zip_fp["sha256"], "size_bytes": zip_fp["size_bytes"]},
        })

        verification = {
            "schema_version": 1,
            "kind": "round2_rollout_verification_and_packet_build",
            "status": "verified_and_review_packet_ready",
            "retraining_performed": False,
            "test_data_used": False,
            "portable_payload": payload_info,
            "return_archive": archive_info,
            "runner_exit": runner,
            "pipeline_status": pipeline["status"],
            "adapter": adapter.provenance(),
            "dev_comparison_summary": {
                "n_unique_dev_prompts": len(per_item),
                "before_joint_accuracy": summary["before"]["diagnosis"]["joint_accuracy"],
                "after_joint_accuracy": summary["after"]["diagnosis"]["joint_accuracy"],
                "delta_joint_accuracy": delta["joint_accuracy"],
                "before_abstain_rate": summary["before"]["diagnosis"]["abstain_rate"],
                "after_abstain_rate": summary["after"]["diagnosis"]["abstain_rate"],
                "paired_joint_changes": dev_comparison["paired_changes_unique_24"]["joint"],
                "r10_overlap_all_identical": r10_overlap_check["all_identical"] if r10_overlap_check else None,
            },
            "review_packet": {
                "packet_id": pkt_manifest["packet_id"],
                "counts": review_counts,
                "train_c1_statuses": train_c1_statuses,
                "dev_c1_statuses": dev_c1_statuses,
                "workbook_html": str(resolved_out / "review-packet/workbooks/workbook.html"),
                "reviewer_zip": str(resolved_out / "review-packet/reviewer-packet.zip"),
                "reviewer_zip_sha256": zip_fp["sha256"],
            },
        }
        _write_json(output / "verification.json", verification)
        return verification
    except BaseException:
        if output.exists():
            shutil.rmtree(output)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-root", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--return-archive", type=Path)
    parser.add_argument("--r10-results", type=Path)
    parser.add_argument("--bt-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--review-guidance", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = verify_and_build(
            job_root=args.job_root,
            results=args.results,
            return_archive=args.return_archive,
            r10_results=args.r10_results,
            bt_dir=args.bt_dir,
            manifest_path=args.manifest,
            tokenizer_dir=args.tokenizer_dir,
            review_guidance=args.review_guidance,
            output_dir=args.output_dir,
        )
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, tarfile.TarError) as exc:
        print(f"Round-2 review packet error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "status": report["status"],
        "dev_comparison_summary": report["dev_comparison_summary"],
        "review_packet": {
            "packet_id": report["review_packet"]["packet_id"],
            "counts": report["review_packet"]["counts"],
            "train_c1_statuses": report["review_packet"]["train_c1_statuses"],
            "workbook_html": report["review_packet"]["workbook_html"],
        },
    }, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
