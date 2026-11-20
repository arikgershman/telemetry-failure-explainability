#!/usr/bin/env python
"""Compare constrained vs unconstrained decoding protocols on identical cohorts."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
from typing import Any

from telemetry_reasoning import experiment_results as er
from telemetry_reasoning import experiments as exp
from telemetry_reasoning.eval.contracts import read_predictions
from telemetry_reasoning.eval.metrics import truth_from_rows
from telemetry_reasoning.models.llm import load_llm_config


def _read_metadata(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _analyze_arm(
    bundle: Path,
    results: Path,
    *,
    allow_synthetic: bool,
) -> dict[str, Any]:
    manifest = exp.verify_experiment(bundle)
    verified = er.verify_gpu_results(bundle, results, score_response_errors=True)
    if verified["synthetic"] and not allow_synthetic:
        raise ValueError("protocol comparison requires real HF runs, never stubs (pass --allow-synthetic only for smoke tests)")
    cfg = load_llm_config(bundle / "configs/llm.yaml")
    variants = sorted(exp.condition_for(manifest).variants)
    budget_by_task: dict[str, list[dict[str, Any]]] = {t: [] for t in exp.TASKS}
    for row in manifest["token_budget"]:
        budget_by_task[row["task"]].append(row)

    per_variant: dict[str, dict[str, Any]] = {}
    for variant in variants:
        per_variant[variant] = {
            "intended": 0, "fit": 0, "context_refused": 0,
            "ok": 0, "abstain": 0, "response_error": 0, "missing": 0,
            "joint_correct": 0, "mode_correct": 0, "subtask_correct": 0,
            "natural_model_choice": 0, "forced_budget_closure": 0,
            "natural_ok": 0, "natural_abstain": 0,
            "forced_ok": 0, "forced_abstain": 0,
            "output_tokens": [], "finish_reasons": Counter(), "error_types": Counter(),
        }

    for task in exp.TASKS:
        truth = {t.pair_id: t for t in truth_from_rows(_read_metadata(bundle / "tasks" / task / "metadata.csv"))}
        run_manifest = exp._json(results / task / "inference/run_manifest.json")
        reqs = {(r["pair_id"], r["model_variant"]): r for r in run_manifest.get("requests", [])}
        comp_by_prompt = {
            c["prompt_sha256"]: c["completion"]
            for c in run_manifest.get("backend_provenance", {}).get("constraints", [])
            if isinstance(c, dict) and isinstance(c.get("prompt_sha256"), str) and isinstance(c.get("completion"), dict)
        }
        error_by_key: dict[tuple[str, str], dict[str, Any]] = {}
        err_path = results / task / "inference/response_errors.jsonl"
        if err_path.is_file():
            for line in err_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    item = json.loads(line)
                    error_by_key[(item["pair_id"], item["model_variant"])] = item
        preds_by_variant = {
            v: {
                rec.pair_id: rec
                for rec in read_predictions(results / task / "inference" / f"{v}.jsonl").records
            }
            for v in variants
        }
        for row in budget_by_task[task]:
            pid, variant = row["pair_id"], row["model_variant"]
            if variant not in per_variant:
                continue
            bucket = per_variant[variant]
            bucket["intended"] += 1
            if not row["fits"]:
                bucket["context_refused"] += 1
                continue
            bucket["fit"] += 1
            req = reqs.get((pid, variant), {})
            if req.get("finish_reason"):
                bucket["finish_reasons"][req["finish_reason"]] += 1
            if type(req.get("output_tokens")) is int:
                bucket["output_tokens"].append(req["output_tokens"])
            if (pid, variant) in error_by_key:
                bucket["response_error"] += 1
                etype = error_by_key[(pid, variant)].get("error_type") or "ResponseError"
                bucket["error_types"][etype] += 1
                continue
            pred = preds_by_variant[variant].get(pid)
            if pred is None:
                bucket["missing"] += 1
                continue
            comp = comp_by_prompt.get(req.get("prompt_sha256"))
            term = comp.get("explanation_termination") if isinstance(comp, dict) else None
            if term == "natural_model_choice":
                bucket["natural_model_choice"] += 1
            elif term == "forced_budget_closure":
                bucket["forced_budget_closure"] += 1
            if pred.status == "abstain":
                bucket["abstain"] += 1
                if term == "natural_model_choice":
                    bucket["natural_abstain"] += 1
                elif term == "forced_budget_closure":
                    bucket["forced_abstain"] += 1
            elif pred.status == "ok":
                bucket["ok"] += 1
                if term == "natural_model_choice":
                    bucket["natural_ok"] += 1
                elif term == "forced_budget_closure":
                    bucket["forced_ok"] += 1
                t_row = truth[pid]
                if pred.predicted_failure_mode == t_row.failure_mode:
                    bucket["mode_correct"] += 1
                if pred.predicted_subtask == t_row.failed_subtask:
                    bucket["subtask_correct"] += 1
                if (pred.predicted_failure_mode == t_row.failure_mode
                        and pred.predicted_subtask == t_row.failed_subtask):
                    bucket["joint_correct"] += 1

    summarized: dict[str, dict[str, Any]] = {}
    overall = Counter()
    all_tokens: list[int] = []
    for variant, b in per_variant.items():
        toks = b["output_tokens"]
        all_tokens.extend(toks)
        valid = b["ok"] + b["abstain"]
        summarized[variant] = {
            "intended": b["intended"],
            "fit": b["fit"],
            "context_refused": b["context_refused"],
            "ok": b["ok"],
            "abstain": b["abstain"],
            "response_error": b["response_error"],
            "missing": b["missing"],
            "parse_valid_rate_intended": valid / b["intended"] if b["intended"] else None,
            "parse_valid_rate_fit": valid / b["fit"] if b["fit"] else None,
            "coverage_intended": b["ok"] / b["intended"] if b["intended"] else None,
            "coverage_fit": b["ok"] / b["fit"] if b["fit"] else None,
            "joint_accuracy_intended": b["joint_correct"] / b["intended"] if b["intended"] else None,
            "joint_accuracy_fit": b["joint_correct"] / b["fit"] if b["fit"] else None,
            "mode_accuracy_fit": b["mode_correct"] / b["fit"] if b["fit"] else None,
            "subtask_accuracy_fit": b["subtask_correct"] / b["fit"] if b["fit"] else None,
            "natural_model_choice": b["natural_model_choice"],
            "forced_budget_closure": b["forced_budget_closure"],
            "natural_ok": b["natural_ok"],
            "natural_abstain": b["natural_abstain"],
            "forced_ok": b["forced_ok"],
            "forced_abstain": b["forced_abstain"],
            "mean_output_tokens": sum(toks) / len(toks) if toks else None,
            "max_output_tokens": max(toks) if toks else None,
            "finish_reasons": dict(b["finish_reasons"]),
            "error_types": dict(b["error_types"]),
        }
        for key in ("intended", "fit", "context_refused", "ok", "abstain", "response_error", "missing",
                    "joint_correct", "mode_correct", "subtask_correct", "natural_model_choice", "forced_budget_closure"):
            overall[key] += b[key]

    valid_all = overall["ok"] + overall["abstain"]
    return {
        "backend": verified["backend"],
        "synthetic": verified["synthetic"],
        "real_model_acceptance": verified["real_model_acceptance"],
        "decoding_constraint": cfg.decoding_constraint,
        "response_policy": cfg.response_policy,
        "prompt_serialization": cfg.prompt_serialization,
        "quantization": cfg.quantization,
        "split": manifest["split"],
        "scope": manifest["scope"],
        "pair_counts": manifest["pair_counts"],
        "manifest_meta": {
            "files": {name: fp for name, fp in manifest["files"].items() if name != "configs/llm.yaml"},
            "tokenizer": manifest["tokenizer"],
            "source_files": manifest["source_files"],
            "condition": exp.condition_for(manifest).model_dump(mode="json"),
            "token_budget": [{k: v for k, v in row.items() if k != "output_constraint"}
                             for row in manifest["token_budget"]],
            "settings": {k: (bool(v) if k in ("prompt_dir", "cache_dir") else v)
                         for k, v in cfg.model_dump(mode="json").items()
                         if k not in ("decoding_constraint", "response_policy")},
        },
        "runtime_by_task": {
            task: {key: exp._json(results / task / "inference/run_manifest.json").get("backend_provenance", {}).get(key)
                   for key in ("runtime", "model", "tokenizer", "device", "device_map", "dtype", "quantization",
                               "effective_quantization", "batch_size", "native_context_window_tokens")}
            for task in exp.TASKS},
        "overall": {
            **{k: overall[k] for k in ("intended", "fit", "context_refused", "ok", "abstain", "response_error", "missing",
                                         "joint_correct", "mode_correct", "subtask_correct",
                                         "natural_model_choice", "forced_budget_closure")},
            "parse_valid_rate_intended": valid_all / overall["intended"] if overall["intended"] else None,
            "parse_valid_rate_fit": valid_all / overall["fit"] if overall["fit"] else None,
            "coverage_intended": overall["ok"] / overall["intended"] if overall["intended"] else None,
            "coverage_fit": overall["ok"] / overall["fit"] if overall["fit"] else None,
            "joint_accuracy_fit": overall["joint_correct"] / overall["fit"] if overall["fit"] else None,
            "joint_accuracy_intended": overall["joint_correct"] / overall["intended"] if overall["intended"] else None,
            "mean_output_tokens": sum(all_tokens) / len(all_tokens) if all_tokens else None,
            "max_output_tokens": max(all_tokens) if all_tokens else None,
        },
        "variants": summarized,
    }


def compare_protocols(
    *,
    baseline_bundle: Path,
    baseline_results: Path,
    constrained_bundle: Path,
    constrained_results: Path,
    allow_synthetic: bool = False,
) -> dict[str, Any]:
    base = _analyze_arm(baseline_bundle, baseline_results, allow_synthetic=allow_synthetic)
    cons = _analyze_arm(constrained_bundle, constrained_results, allow_synthetic=allow_synthetic)
    for field in ("split", "scope", "pair_counts", "prompt_serialization", "quantization", "manifest_meta", "runtime_by_task"):
        if base[field] != cons[field]:
            raise ValueError(f"protocol comparison arms differ on {field}; cohorts must be identical")
    base.pop("manifest_meta")
    cons.pop("manifest_meta")
    deltas = {
        "parse_valid_rate_fit_delta": (
            (cons["overall"]["parse_valid_rate_fit"] - base["overall"]["parse_valid_rate_fit"])
            if cons["overall"]["parse_valid_rate_fit"] is not None and base["overall"]["parse_valid_rate_fit"] is not None
            else None
        ),
        "coverage_fit_delta": (
            (cons["overall"]["coverage_fit"] - base["overall"]["coverage_fit"])
            if cons["overall"]["coverage_fit"] is not None and base["overall"]["coverage_fit"] is not None
            else None
        ),
        "joint_accuracy_fit_delta": (
            (cons["overall"]["joint_accuracy_fit"] - base["overall"]["joint_accuracy_fit"])
            if cons["overall"]["joint_accuracy_fit"] is not None and base["overall"]["joint_accuracy_fit"] is not None
            else None
        ),
        "abstain_delta": cons["overall"]["abstain"] - base["overall"]["abstain"],
        "response_error_delta": cons["overall"]["response_error"] - base["overall"]["response_error"],
    }
    return {
        "schema_version": 1,
        "kind": "output_protocol_comparison",
        "split": base["split"],
        "scope": base["scope"],
        "pair_counts": base["pair_counts"],
        "prompt_serialization": base["prompt_serialization"],
        "changed_settings": {key: {"baseline": base[key], "constrained": cons[key]}
                             for key in ("decoding_constraint", "response_policy") if base[key] != cons[key]},
        "parser_policy_matched": base["response_policy"] == cons["response_policy"],
        "baseline": base,
        "constrained": cons,
        "deltas_constrained_minus_baseline": deltas,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-bundle", type=Path, required=True)
    parser.add_argument("--baseline-results", type=Path, required=True)
    parser.add_argument("--constrained-bundle", type=Path, required=True)
    parser.add_argument("--constrained-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-synthetic", action="store_true", help="allow stub results in unit tests only")
    args = parser.parse_args(argv)
    try:
        if args.output.exists() or args.output.is_symlink():
            raise ValueError("comparison output must be absent")
        report = compare_protocols(
            baseline_bundle=args.baseline_bundle,
            baseline_results=args.baseline_results,
            constrained_bundle=args.constrained_bundle,
            constrained_results=args.constrained_results,
            allow_synthetic=args.allow_synthetic,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"output": str(args.output), "deltas": report["deltas_constrained_minus_baseline"]}, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
