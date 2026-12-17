#!/usr/bin/env python
"""Combine the final held-out study's per-task metrics into one results table.

    python scripts/summarize_final_study.py --results <job>/results

Reads per-task metrics, predictions and request manifests. Macro-F1 is per task
only. Full-set and fitting accuracies pool over their respective input counts.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from telemetry_reasoning.eval.contracts import index_predictions, read_predictions
from telemetry_reasoning.eval.metrics import EvalConfig, evaluate, truth_from_rows
from telemetry_reasoning.io import read_metadata_csv

TASKS = ("pick_up_object", "transport_object")
ORDER = ("baseline_1", "baseline_2", "baseline_3", "main", "main_r09_adapter")
LABELS = {
    "baseline_1": "B1 rules (failure only)",
    "baseline_2": "B2 LLM, failure only",
    "baseline_3": "B3 LLM, paired, no divergence",
    "main": "Main (base model)",
    "main_r09_adapter": "Main + R09 DPO adapter",
}
ACCURACIES = ("failure_mode_accuracy", "failed_subtask_accuracy", "joint_accuracy")
FITTING_ACCURACIES = tuple(f"fitting_{key}" for key in ACCURACIES)
RATES = (*ACCURACIES, "coverage", "abstain_rate", "error_rate")
COLUMNS = ("condition", "task", "n", *RATES, "n_fitting", "input_fit_rate",
           *FITTING_ACCURACIES, "evidence_support_rate", "macro_f1")
LLM_RUNS = {"baseline_2": "base-b2b3", "baseline_3": "base-b2b3",
            "main": "base-main", "main_r09_adapter": "adapter"}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def fitting_metrics(run: Path, variant: str, truth) -> dict:
    """Score every input that fit this variant's budget, including abstentions."""
    manifest = read_json(run / "run_manifest.json")
    cfg = manifest["config"]
    limit = cfg["context_window_tokens"] - cfg["max_new_tokens"]
    requests = [r for r in manifest["requests"] if r["model_variant"] == variant]
    ids = {t.pair_id for t in truth}
    if (len(requests) != len(ids) or {r["pair_id"] for r in requests} != ids
            or any(type(r.get("input_tokens")) is not int or r["input_tokens"] < 1 for r in requests)):
        raise ValueError(f"{run}: incomplete or invalid token counts for {variant}")
    fitting = {r["pair_id"] for r in requests if r["input_tokens"] <= limit}
    predictions = index_predictions(read_predictions(run / f"{variant}.jsonl"), ids)
    fit_truth = [t for t in truth if t.pair_id in fitting]
    metrics = evaluate(fit_truth, predictions, EvalConfig(), variants=[variant])
    scores = metrics["variants"][variant]["slices"]["all"]
    return {"n_fitting": len(fitting), "input_fit_rate": rate(len(fitting), len(ids)),
            **{f"fitting_{key}": scores[key] for key in ACCURACIES}}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--job-root", type=Path, help="Prepared job directory (defaults to the parent of results)")
    args = parser.parse_args(argv)
    job = args.job_root or args.results.parent

    rows = {}
    evidence = {}
    try:
        for task in TASKS:
            truth = truth_from_rows(read_metadata_csv(job / "inputs" / "test" / task / "metadata.csv"))
            reports = {arm: read_json(args.results / "eval" / arm / task / "metrics.json")
                       for arm in ("base", "adapter")}
            for condition in ORDER:
                arm = "adapter" if condition == "main_r09_adapter" else "base"
                variant = "main" if arm == "adapter" else condition
                entry = reports[arm]["variants"][variant]
                scores = entry["slices"]["all"]
                if scores["n"] != len(truth):
                    raise ValueError(f"{task}/{condition}: metrics and metadata counts differ")
                ev = entry["evidence"]
                evidence[condition, task] = (ev["n_supported"], ev["n_items"] - ev["n_unverifiable"])
                row = {"condition": condition, "task": task, "n": scores["n"],
                       **{key: scores[key] for key in RATES},
                       "macro_f1": scores["macro_f1"], "evidence_support_rate": ev["support_rate"]}
                if condition in LLM_RUNS:
                    row.update(fitting_metrics(args.results / LLM_RUNS[condition] / task, variant, truth))
                rows[condition, task] = row
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    table = []
    for condition in ORDER:
        per_task = [rows[condition, task] for task in TASKS]
        table.extend(per_task)
        total = sum(row["n"] for row in per_task)
        supported, checked = map(sum, zip(*(evidence[condition, task] for task in TASKS)))
        pooled = {"condition": condition, "task": "both tasks", "n": total,
                  "evidence_support_rate": rate(supported, checked)}
        for key in RATES:
            pooled[key] = rate(sum((row[key] or 0) * row["n"] for row in per_task), total)
        if condition in LLM_RUNS:
            # Tasks can have different fit rates. Weight each by its fitting pair count.
            n_fit = sum(row["n_fitting"] for row in per_task)
            pooled.update(n_fitting=n_fit, input_fit_rate=rate(n_fit, total))
            for key in FITTING_ACCURACIES:
                pooled[key] = rate(sum((row[key] or 0) * row["n_fitting"] for row in per_task), n_fit)
        table.append(pooled)

    with (args.results / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(table)

    def pct(v):
        return "–" if v is None else f"{100 * v:.1f}"

    lines = ["# Final held-out test results", "",
             "Full-set accuracy includes every test pair. Fitting accuracy includes every input that "
             "fits the context budget after reserving output tokens. Abstentions and errors count as "
             "wrong in both. Coverage measures answered inputs. Fit metrics apply to LLM conditions.", "",
             "| Condition | Task | n | Mode acc. | Subtask acc. | Joint acc. | Fit n | Input fit | "
             "Fit mode acc. | Fit subtask acc. | Fit joint acc. | Coverage | Evidence supported | Macro-F1 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in table:
        full = [pct(r[key]) for key in ACCURACIES]
        fit = [str(r.get("n_fitting", "–")), pct(r.get("input_fit_rate")),
               *(pct(r.get(key)) for key in FITTING_ACCURACIES)]
        other = [pct(r.get(key)) for key in ("coverage", "evidence_support_rate", "macro_f1")]
        lines.append("| " + " | ".join([LABELS[r["condition"]], r["task"], str(r["n"]),
                                        *full, *fit, *other]) + " |")
    lines += ["", "Grouped (initial-condition) bootstrap intervals are in each eval/*/<task>/metrics.json."]
    (args.results / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
