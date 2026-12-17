#!/usr/bin/env python
"""Compute the dataset statistics and LaTeX tables for the final report (Section 4).

Run on the machine that has the processed data (CPU only, no model weights):

    PYTHONPATH=src .venv/bin/python scripts/dataset_stats.py \\
        --bt-root data/processed/production-v2-20261120 \\
        --manifest runs/dataset-v2-certification-20261120/handoff/dataset_manifest.json \\
        --batch data/raw/dataset-v2-20261120/batch_20261120_131205_d90f9d96 \\
        --tokenizer-dir data/raw/tokenizers/llama31-8b-0e9e39f \\
        --output-dir runs/report-dataset-stats

``--batch`` (raw CSVs) and ``--tokenizer-dir`` are optional; without them the raw-row
and prompt-token columns are skipped. Writes ``stats.json``, ``tables.tex`` and
``example_pair.json`` (one compact real example for a figure). Counting prompt
tokens does not run any model and reveals no predictions.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from telemetry_reasoning.schemas import PairedBehaviorTree  # noqa: E402

TASKS = ("pick_up_object", "transport_object")
SPLITS = ("train", "dev", "test")
VARIANTS = ("baseline_2", "baseline_3", "main")
CONTEXT, RESERVE = 49152, 2048  # configs/llm-dpo-pilot-49k-v1.yaml
MODES = ("position_error", "orientation_error", "inadequate_grip_strength", "early_gripper_release")


def summary(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    ordered = sorted(values)
    pick = lambda q: ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1) + 0.5))]
    return {"n": len(values), "min": ordered[0], "median": statistics.median(values),
            "mean": statistics.fmean(values), "p90": pick(0.9), "max": ordered[-1]}


def run_stats(tree: PairedBehaviorTree) -> dict:
    succ = [s for node in tree.subtasks for s in node.success_samples]
    fail = [s for node in tree.subtasks for s in node.failure_samples]
    observed = [n.subtask.value for n in tree.subtasks if n.failure_observation_status == "observed"]
    first = None  # stage where success and failure first diverge (earliest crossing)
    for node in tree.subtasks:
        div = node.deterministic_divergence
        if node.divergence_status == "computed" and div and div.first_divergence_timestamp is not None:
            if first is None or div.first_divergence_timestamp < first[1]:
                first = (node.subtask.value, div.first_divergence_timestamp)
    return {
        "success_duration_s": succ[-1].timestamp if succ else None,
        "failure_duration_s": fail[-1].timestamp if fail else None,
        "success_kept_samples": len(succ), "failure_kept_samples": len(fail),
        "failure_stages_observed": len(observed), "stages_total": len(tree.subtasks),
        "failure_truncated": len(observed) < len(tree.subtasks),
        "first_divergence_stage": first[0] if first else None,
        "first_divergence_s": first[1] if first else None,
    }


def csv_rows(path: Path) -> int | None:
    try:
        with path.open("rb") as handle:
            return max(0, sum(1 for _ in handle) - 1)
    except OSError:
        return None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bt-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--batch", type=Path, help="raw batch dir with <task>/metadata.csv and CSV traces")
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    split_of = {(r["task"], r["pair_id"]): (s, str(r["initial_condition_id"]))
                for s, rows in manifest["splits"]["splits"].items() for r in rows}

    tokenizer = None
    if args.tokenizer_dir:
        from telemetry_reasoning.experiments import load_cpu_tokenizer, prompt_token_count
        from telemetry_reasoning.models.llm import load_llm_config
        from telemetry_reasoning.models.prompts import build_prompt
        tokenizer, _ = load_cpu_tokenizer(args.tokenizer_dir)
        serialization = load_llm_config(ROOT / "configs/llm-dpo-pilot-49k-v1.yaml").prompt_serialization

    rows = []
    example = None
    for task in TASKS:
        for path in sorted((args.bt_root / task / "enriched-bt").glob("pair_*_bt.json")):
            tree = PairedBehaviorTree.model_validate_json(path.read_bytes())
            md = tree.metadata
            split, group = split_of[(task, md.pair_id)]
            row = {"task": task, "pair_id": md.pair_id, "split": split, "initial_condition_id": group,
                   "failure_mode": md.failure_mode.value, "failed_subtask": md.failed_subtask.value,
                   "perturbation_param": md.perturbation_param, "perturbation_value": md.perturbation_value,
                   **run_stats(tree)}
            if args.batch:
                row["success_raw_rows"] = csv_rows(args.batch / task / md.success_file)
                row["failure_raw_rows"] = csv_rows(args.batch / task / md.failure_file)
            if tokenizer is not None:
                for variant in VARIANTS:
                    prompt = build_prompt(tree, variant, serialization=serialization)
                    row[f"tokens_{variant}"] = prompt_token_count(tokenizer, prompt)
            rows.append(row)
            if (example is None and task == "pick_up_object" and split == "train"
                    and md.failure_mode.value == "inadequate_grip_strength"):
                example = json.loads(tree.model_dump_json())
        print(f"{task}: {sum(r['task'] == task for r in rows)} pairs", file=sys.stderr)

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    stats: dict = {"n_pairs": len(rows), "by_task": {}}
    for task in TASKS:
        tr = [r for r in rows if r["task"] == task]
        t = stats["by_task"][task] = {}
        t["split_pairs"] = dict(Counter(r["split"] for r in tr))
        t["split_groups"] = {s: len({r["initial_condition_id"] for r in tr if r["split"] == s}) for s in SPLITS}
        t["mode_by_split"] = {m: {s: sum(r["failure_mode"] == m and r["split"] == s for r in tr) for s in SPLITS} for m in MODES}
        t["failed_subtask_by_mode"] = {m: dict(Counter(r["failed_subtask"] for r in tr if r["failure_mode"] == m)) for m in MODES}
        t["perturbation_param_by_mode"] = {m: dict(Counter(r["perturbation_param"] for r in tr if r["failure_mode"] == m)) for m in MODES}
        for key in ("success_duration_s", "failure_duration_s", "success_kept_samples", "failure_kept_samples",
                    "success_raw_rows", "failure_raw_rows", *(f"tokens_{v}" for v in VARIANTS)):
            if any(key in r for r in tr):
                t[key] = summary([r.get(key) for r in tr])
        t["failure_truncated_pairs"] = sum(r["failure_truncated"] for r in tr)
        labelled = [r for r in tr if r["first_divergence_stage"] is not None]
        t["first_divergence_in_failed_stage"] = {
            "n_with_divergence": len(labelled),
            "n_no_divergence_reported": len(tr) - len(labelled),
            "matches_labelled_failed_subtask": sum(r["first_divergence_stage"] == r["failed_subtask"] for r in labelled),
            "by_mode": {m: {"n": sum(r["failure_mode"] == m for r in labelled),
                            "match": sum(r["failure_mode"] == m and r["first_divergence_stage"] == r["failed_subtask"] for r in labelled)}
                        for m in MODES},
        }
        if tokenizer is not None:
            t["fits_49k"] = {v: {s: f"{sum(r['split'] == s and r[f'tokens_{v}'] + RESERVE <= CONTEXT for r in tr)}/{sum(r['split'] == s for r in tr)}"
                                 for s in SPLITS} for v in VARIANTS}
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    with (out / "per_pair.jsonl").open("w") as handle:
        for r in rows:
            handle.write(json.dumps(r) + "\n")
    if example:
        (out / "example_pair.json").write_text(json.dumps(example, indent=1) + "\n")

    # ---- LaTeX tables -------------------------------------------------------
    nice = {"position_error": "Position error", "orientation_error": "Orientation error",
            "inadequate_grip_strength": "Inadequate grip", "early_gripper_release": "Early release"}
    lines = [r"% Table: pairs per failure mode and split",
             r"\begin{table}[t]\centering\small",
             r"\begin{tabular}{llrrrr}\hline",
             r"Task & Failure mode & Train & Dev & Test & Failed stage(s) \\ \hline"]
    for task in TASKS:
        t = stats["by_task"][task]
        for i, m in enumerate(MODES):
            c = t["mode_by_split"][m]
            stages = ", ".join(f"{k.replace('_', ' ')} ({v})" for k, v in sorted(t["failed_subtask_by_mode"][m].items()))
            lines.append(f"{task.replace('_object', '').replace('_', ' ') if i == 0 else ''} & {nice[m]} & "
                         f"{c['train']} & {c['dev']} & {c['test']} & {stages} \\\\")
        lines.append(r"\hline")
    lines += [r"\end{tabular}",
              r"\caption{Paired success/failure runs per failure mode and split, with the stage the fault was injected in.}",
              r"\label{tab:data-modes}\end{table}", ""]

    def fmt(s, key, digits=1):
        return "--" if not s or s.get(key) is None else f"{s[key]:,.{digits}f}"

    lines += [r"% Table: trace length, compression and prompt size (medians)",
              r"\begin{table}[t]\centering\small",
              r"\begin{tabular}{lrr}\hline",
              r" & Pick up & Transport \\ \hline"]
    spec = [("Success run length (s)", "success_duration_s", 1),
            ("Raw rows per success run", "success_raw_rows", 0),
            ("Kept samples per success run", "success_kept_samples", 0),
            ("Kept samples per failure run", "failure_kept_samples", 0),
            ("Prompt tokens, B2 (failure only)", "tokens_baseline_2", 0),
            ("Prompt tokens, B3 (paired)", "tokens_baseline_3", 0),
            ("Prompt tokens, main (paired + div.)", "tokens_main", 0)]
    for label, key, d in spec:
        a, b = stats["by_task"][TASKS[0]].get(key), stats["by_task"][TASKS[1]].get(key)
        if a or b:
            lines.append(f"{label} & {fmt(a, 'median', d)} & {fmt(b, 'median', d)} \\\\")
    lines += [r"\hline\end{tabular}",
              r"\caption{Median trace length, compression and prompt size per task (Llama-3.1 tokenizer).}",
              r"\label{tab:data-size}\end{table}"]
    (out / "tables.tex").write_text("\n".join(lines) + "\n")
    print(json.dumps({t: {k: v for k, v in s.items() if k in ("split_pairs", "failure_truncated_pairs",
                                                              "first_divergence_in_failed_stage", "fits_49k")}
                      for t, s in stats["by_task"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
