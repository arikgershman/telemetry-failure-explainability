# Round-2 DPO (R12) Verification and Dev Comparison Report

- **Comparison status**: `compared` (`comparison_valid=True`)
- **Test data used**: `false`
- **Reviewed training/dev preferences**: `32 train / 8 dev`
- **Optimizer steps**: `24` (`96` pair exposures)
- **Post-training DPO dev loss**: `0.3611` (reward accuracy `1.000`, margin `8.4529`)
- **Baseline drift check (R12 dev-control vs R11 dev-control)**: `exact_completions_matched=24/24`, `diagnosis_matches=24/24`, `zero_drift=True`

## Aggregate Dev Metrics (24 Unique Fitting Prompts)

| Metric | Pre-DPO Base | Round-1 DPO (R09) | Round-2 DPO (R12) | Delta vs Base | Delta vs R1 |
|---|---:|---:|---:|---:|---:|
| `failure_mode_accuracy` | 0.333 | 0.417 | 0.375 | +0.042 | -0.042 |
| `failed_subtask_accuracy` | 0.958 | 1.000 | 1.000 | +0.042 | +0.000 |
| `joint_accuracy` | 0.333 | 0.417 | 0.375 | +0.042 | -0.042 |
| `coverage` | 0.958 | 1.000 | 1.000 | +0.042 | +0.000 |
| `abstain_rate` | 0.042 | 0.000 | 0.000 | -0.042 | +0.000 |
| `error_rate` | 0.000 | 0.000 | 0.000 | +0.000 | +0.000 |

## Multiplicity-Weighted Dev Metrics (All 48 Fitting Dev Pairs)

| Metric | Pre-DPO Base | Round-1 DPO (R09) | Round-2 DPO (R12) | Delta vs Base | Delta vs R1 |
|---|---:|---:|---:|---:|---:|
| `failure_mode_accuracy` | 0.396 | 0.458 | 0.417 | +0.021 | -0.042 |
| `failed_subtask_accuracy` | 0.958 | 1.000 | 1.000 | +0.042 | +0.000 |
| `joint_accuracy` | 0.396 | 0.458 | 0.417 | +0.021 | -0.042 |
| `coverage` | 0.958 | 1.000 | 1.000 | +0.042 | +0.000 |
| `abstain_rate` | 0.042 | 0.000 | 0.000 | -0.042 | +0.000 |
| `error_rate` | 0.000 | 0.000 | 0.000 | +0.000 | +0.000 |

## Breakdown by Dev Membership Slice (Zero Gradients on All 24 Dev Prompts)

| Slice | n | Base Joint | R1 Joint | R2 Joint |
|---|---:|---:|---:|---:|
| `r09_dev_packet` | 4 | 0.250 (1/4) | 0.500 (2/4) | 0.250 (1/4) |
| `round2_dev_packet` | 4 | 0.000 (0/4) | 0.250 (1/4) | 0.250 (1/4) |
| `unreviewed_dev` | 16 | 0.438 (7/16) | 0.438 (7/16) | 0.438 (7/16) |

## Breakdown by Task & Failure Mode (24 Unique Dev Prompts)

| Task:Mode | n | Base Joint | R1 Joint | R2 Joint |
|---|---:|---:|---:|---:|
| `pick_up_object:orientation_error` | 5 | 0.000 (0/5) | 0.200 (1/5) | 0.400 (2/5) |
| `pick_up_object:position_error` | 4 | 0.750 (3/4) | 1.000 (4/4) | 0.500 (2/4) |
| `transport_object:early_gripper_release` | 5 | 0.000 (0/5) | 0.000 (0/5) | 0.000 (0/5) |
| `transport_object:inadequate_grip_strength` | 5 | 0.000 (0/5) | 0.000 (0/5) | 0.000 (0/5) |
| `transport_object:position_error` | 5 | 1.000 (5/5) | 1.000 (5/5) | 1.000 (5/5) |

## Paired Transitions (Joint Accuracy)

- **Base → Round-2**: `+3` improved, `-2` regressed (`improved=['pick_up_object/000005', 'pick_up_object/000135', 'pick_up_object/000474']`, `regressed=['pick_up_object/000010', 'pick_up_object/000379']`)
- **Round-1 → Round-2**: `+1` improved, `-2` regressed (`improved=['pick_up_object/000474']`, `regressed=['pick_up_object/000010', 'pick_up_object/000379']`)
