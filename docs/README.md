# Project documentation

The final evaluation ran on December 16, 2026, on 200 held-out pairs from certified dataset v2. Start with the [held-out study report](../results/r14-held-out/REPORT.md), the [results index](../results/README.md), and the [CPU verification commands](../README.md#reproduce-the-held-out-summary).

## Methods and implementation

| Topic | Where to look |
| --- | --- |
| Simulation, telemetry, and end-to-end example | [Pipeline walkthrough](telemetry-pipeline.md) |
| Compression, alignment, and divergence | [Parser documentation](../src/telemetry_reasoning/parser/README.md) |
| Prompt variants and inference code | [Model documentation](../src/telemetry_reasoning/models/README.md) |
| Dataset v2 splits, replay, and compression evidence | [Certification record](dataset-v2-certification-20261120.md) and [release verification](../results/README.md#restore-and-verify-dataset-v2) |
| Frozen study inputs and execution | [Study specification](../results/r14-held-out/study_spec.json), [preparation script](../scripts/prepare_final_study.py), and [study runner](../scripts/run_final_study.sh) |

## Project history

The plans, handoffs, and lab runbooks record what was known at each milestone. Their checkboxes, local `runs/` paths, and machine-specific commands describe those stages.

- The [original workstream plan](archive/project-todo.md) records named track owners and milestone deliverables. See also the [November completion plan](todo-completion-plan-20261119.md) and [status snapshot](completion-status-20261119.md).
- [Dataset v1 restoration](dataset-release.md) and [original dataset handoff](track2-dataset-handoff.md). The root-level dataset JSON files record the earlier archive. R14 uses the frozen manifests in the v2 release.
- [Early GPU handoff](gpu-handoff.md), [R05 development results](progress-and-r05-results-20261121.md), and [R14 lab runbook](ALIENWARE_RUNBOOK_12_FINAL_TEST.md). The [results index](../results/README.md) links to the published development comparisons.
