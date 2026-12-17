# R14 held-out results for the paper

R14 is the December 16 evaluation on 200 held-out success/failure pairs, with 100 pairs for each task and five conditions. Start with [REPORT.md](REPORT.md) for the findings and [summary.csv](summary.csv) for the original results table.

## Files for tables, figures, and analysis

| File or folder | Contents |
|---|---|
| [summary.csv](summary.csv) and [summary.md](summary.md) | Original full-test and fitting-only scores, answer coverage, evidence support, and per-task macro-F1 |
| [plot-data/cohort_metrics.csv](plot-data/cohort_metrics.csv) | Counts and rates by condition, task, and denominator, including the same-input comparison |
| [plot-data/by_failure_mode.csv](plot-data/by_failure_mode.csv) | True and predicted class counts, answer status counts, and accuracy by failure mode |
| [pairs.csv](pairs.csv) | All 1,000 condition-by-pair outcomes, with observed labels, predicted labels, input tokens, status, and initial-condition group |
| [comparisons.csv](comparisons.csv) | Paired joint-accuracy differences and counts of cases gained or lost |
| `eval/base/` and `eval/adapter/` | Per-task metrics JSON and CSV, confusion matrices, and 24 PNG plots. Each metrics JSON includes the evaluator's grouped bootstrap intervals |
| `predictions/` | The original prediction records with explanations and evidence citations for qualitative examples |
| [study_spec.json](study_spec.json), `configs/`, and [verification.txt](verification.txt) | Frozen conditions, evaluator settings, and integrity and analysis checks |

## Denominators and units

- `full_test` is the primary comparison. Each condition uses 100 pairs per task and 200 pooled. Abstentions and context rejections count as incorrect.
- `condition_fits` uses the fitting inputs for each LLM condition. Different conditions can have different denominators.
- `all_llms_fit` uses the same 99 pairs for the four LLM conditions, with 21 pickup and 78 transport cases. This comparison and the paired bootstrap intervals in the report are supplemental analyses.
- Accuracy and coverage in CSVs are fractions. Multiply by 100 for percentages. In the failure-mode table, `n` is the number with that true mode in the selected cohort. `predicted_as_mode` counts predictions of that mode across the entire cohort. An empty rate means its denominator is zero.
- Join observations on both `task` and `pair_id`. The `group` field records the initial-condition group within each task. `joint` requires both the mode and subtask to be correct. R09 is the divergence-aware Main condition with the frozen adapter.
- Automated evidence support measures whether citations match recorded telemetry. Human explanation ratings are unavailable in this result set.

The dataset-wide statistics previously shared cover a different scope. This archive contains the held-out results and the data needed to plot and analyze them.
