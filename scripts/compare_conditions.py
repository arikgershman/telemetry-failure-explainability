#!/usr/bin/env python
"""Compare matched adapter_disabled vs adapter_enabled GPU evaluation results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

from telemetry_reasoning import experiment_results as er
from telemetry_reasoning import experiments as exp
from telemetry_reasoning.eval.contracts import read_predictions
from telemetry_reasoning.eval.metrics import (
    _outcome, load_eval_config, load_manifest, paired_grouped_delta_uncertainty, truth_from_rows,
)
from telemetry_reasoning.eval.plots import plot_condition_comparison, save_figure
from telemetry_reasoning.experiment_conditions import verify_matched_conditions
from telemetry_reasoning.models.llm import load_llm_config


def _read_metadata(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _load_task_outcomes(bundle: Path, results: Path, task: str, split: str, variant: str = "main"):
    source = bundle / "tasks" / task
    truth_all = truth_from_rows(_read_metadata(source / "metadata.csv"))
    manifest = load_manifest(source / "task_manifest.json")
    truth = [t for t in truth_all if manifest.splits[t.pair_id] == split]
    valid_ids = {t.pair_id for t in truth_all}
    pred_path = results / task / "inference" / f"{variant}.jsonl"
    indexed = {}
    for rec in read_predictions(pred_path).records:
        if rec.pair_id in valid_ids:
            indexed[(rec.pair_id, rec.model_variant)] = rec
    pairs = [(t, _outcome(indexed.get((t.pair_id, variant)))) for t in truth]
    return pairs, manifest.initial_condition_ids, truth, indexed


def compare_conditions(
    *,
    disabled_bundle: Path,
    disabled_results: Path,
    enabled_bundle: Path,
    enabled_results: Path,
    output_dir: Path,
    four_variant_bundle: Path | None = None,
    four_variant_results: Path | None = None,
    repeats: int | None = None,
    seed: int | None = None,
    dpi: int = 150,
) -> dict[str, Any]:
    output_dir = exp._fresh(output_dir)
    if (four_variant_bundle is None) != (four_variant_results is None):
        raise ValueError("--four-variant-bundle and --four-variant-results must be supplied together")

    matched = verify_matched_conditions(
        disabled_bundle, enabled_bundle,
        disabled_results=disabled_results, enabled_results=enabled_results,
    )
    disabled_manifest = exp.verify_experiment(disabled_bundle)
    split = disabled_manifest["split"]
    eval_cfg = load_eval_config(disabled_bundle / "configs/eval.yaml")
    repeats = eval_cfg.uncertainty.bootstrap_repeats if repeats is None else repeats
    seed = eval_cfg.uncertainty.seed if seed is None else seed

    per_task: dict[str, Any] = {}
    pooled_disabled: list[tuple[Any, Any]] = []
    pooled_enabled: list[tuple[Any, Any]] = []
    pooled_groups: dict[str, str] = {}
    fit_ids = {(row["task"], row["pair_id"]) for row in disabled_manifest.get("token_budget", [])
               if row.get("model_variant") == "main" and row.get("fits") is True}
    pooled_fitting_a, pooled_fitting_b, pooled_answered_a, pooled_answered_b = [], [], [], []

    for task in exp.TASKS:
        dis_pairs, cond_ids, truth, dis_idx = _load_task_outcomes(disabled_bundle, disabled_results, task, split)
        en_pairs, _, _, en_idx = _load_task_outcomes(enabled_bundle, enabled_results, task, split)
        paired = paired_grouped_delta_uncertainty(dis_pairs, en_pairs, cond_ids, repeats=repeats, seed=seed)
        per_task[task] = paired
        for (td, od), (te, oe) in zip(dis_pairs, en_pairs, strict=True):
            prefixed_id = f"{task}:{td.pair_id}"
            pooled_groups[prefixed_id] = cond_ids[td.pair_id]
            pooled_disabled.append((type(td)(prefixed_id, td.task, td.failed_subtask, td.failure_mode), od))
            pooled_enabled.append((type(te)(prefixed_id, te.task, te.failed_subtask, te.failure_mode), oe))
            if (task, td.pair_id) in fit_ids:
                pooled_fitting_a.append(pooled_disabled[-1])
                pooled_fitting_b.append(pooled_enabled[-1])
            if od.kind == oe.kind == "ok":
                pooled_answered_a.append(pooled_disabled[-1])
                pooled_answered_b.append(pooled_enabled[-1])

    pooled = paired_grouped_delta_uncertainty(
        pooled_disabled, pooled_enabled, pooled_groups, repeats=repeats, seed=seed,
    )

    reference_section = None
    if four_variant_bundle is not None and four_variant_results is not None:
        fv_verified = er.verify_gpu_results(four_variant_bundle, four_variant_results, score_response_errors=True)
        fv_cfg = load_llm_config(four_variant_bundle / "configs/llm.yaml").model_dump(mode="json")
        disabled_quant = matched["runtime_by_task"][exp.TASKS[0]]["quantization"]
        reference_section = {
            "separate_quantization_regime": fv_cfg["quantization"] != disabled_quant,
            "not_directly_pooled_with_quantized_adapter_comparison": True,
            "quantization": fv_cfg["quantization"],
            "dtype": fv_cfg["dtype"],
            "decoding_constraint": fv_cfg["decoding_constraint"],
            "real_model_acceptance": fv_verified["real_model_acceptance"],
            "request_coverage": fv_verified["request_coverage"],
        }

    report = {
        "schema_version": 1,
        "kind": "matched_condition_evaluation",
        "split": split,
        "matched_verification": matched,
        "pooled": pooled,
        "secondary": {
            "common_fitting": paired_grouped_delta_uncertainty(
                pooled_fitting_a, pooled_fitting_b, pooled_groups, repeats=repeats, seed=seed),
            "both_answered": paired_grouped_delta_uncertainty(
                pooled_answered_a, pooled_answered_b, pooled_groups, repeats=repeats, seed=seed),
        },
        "tasks": per_task,
        "separate_unquantized_four_variant_reference": reference_section,
    }

    output_dir.mkdir(parents=True)
    (output_dir / "condition_comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    csv_rows = []
    for scope_name, section in [("all", pooled), *per_task.items()]:
        for metric_name, vals in section["deltas"].items():
            csv_rows.append({"scope": scope_name, "metric": metric_name, **vals})
    with (output_dir / "condition_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["scope", "metric", "a", "b", "delta", "low", "high", "ci_excludes_zero"],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    fig = plot_condition_comparison(pooled, title=f"Matched Adapter Comparison ({split}, all tasks)")
    save_figure(fig, output_dir / "plots/condition_comparison.png", dpi=dpi)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--disabled-bundle", type=Path, required=True)
    parser.add_argument("--disabled-results", type=Path, required=True)
    parser.add_argument("--enabled-bundle", type=Path, required=True)
    parser.add_argument("--enabled-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--four-variant-bundle", type=Path)
    parser.add_argument("--four-variant-results", type=Path)
    parser.add_argument("--repeats", type=int, help="default: frozen evaluation configuration")
    parser.add_argument("--seed", type=int, help="default: frozen evaluation configuration")
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args(argv)
    try:
        report = compare_conditions(
            disabled_bundle=args.disabled_bundle,
            disabled_results=args.disabled_results,
            enabled_bundle=args.enabled_bundle,
            enabled_results=args.enabled_results,
            output_dir=args.output_dir,
            four_variant_bundle=args.four_variant_bundle,
            four_variant_results=args.four_variant_results,
            repeats=args.repeats,
            seed=args.seed,
            dpi=args.dpi,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"output_dir": str(args.output_dir), "pooled_deltas": report["pooled"]["deltas"]}, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
