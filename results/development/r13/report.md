# Step-A RPO Diagnostic (R13) Verification and Dev Comparison Report

- **Comparison status**: `compared` (`comparison_valid=True`)
- **Test data used**: `false`
- **Reviewed training/dev preferences**: `32 train / 8 dev` (byte-identical to R12)
- **Optimizer steps**: `24` (`96` pair exposures)
- **Post-training dev RPO metrics**: total loss `1.2900`, DPO loss `0.5007`, NLL loss `0.7893`, reward acc `1.000`, margin `0.2206`, chosen delta `+0.2426`, rejected delta `+0.0220`
- **Baseline drift check (R13 dev-control vs R11 dev-control)**: `exact_completions_matched=24/24`, `diagnosis_matches=24/24`, `zero_drift=True`
- **Baseline drift check (R13 dev-control vs R12 dev-control)**: `exact_completions_matched=24/24`, `diagnosis_matches=24/24`, `zero_drift=True`

## Aggregate Dev Metrics (24 Unique Fitting Prompts)

| Metric | Pre-DPO Base | R1 DPO (R09) | R2 Pure-DPO (R12) | Step-A RPO (R13) | Delta vs Base | Delta vs R1 | Delta vs R2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `failure_mode_accuracy` | 0.333 | 0.417 | 0.375 | 0.375 | +0.042 | -0.042 | +0.000 |
| `failed_subtask_accuracy` | 0.958 | 1.000 | 1.000 | 0.917 | -0.042 | -0.083 | -0.083 |
| `joint_accuracy` | 0.333 | 0.417 | 0.375 | 0.292 | -0.042 | -0.125 | -0.083 |
| `coverage` | 0.958 | 1.000 | 1.000 | 1.000 | +0.042 | +0.000 | +0.000 |
| `abstain_rate` | 0.042 | 0.000 | 0.000 | 0.000 | -0.042 | +0.000 | +0.000 |
| `error_rate` | 0.000 | 0.000 | 0.000 | 0.000 | +0.000 | +0.000 | +0.000 |

## Multiplicity-Weighted Dev Metrics (All 48 Fitting Dev Pairs)

| Metric | Pre-DPO Base | R1 DPO (R09) | R2 Pure-DPO (R12) | Step-A RPO (R13) | Delta vs Base | Delta vs R1 | Delta vs R2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `failure_mode_accuracy` | 0.396 | 0.458 | 0.417 | 0.396 | +0.000 | -0.062 | -0.021 |
| `failed_subtask_accuracy` | 0.958 | 1.000 | 1.000 | 0.875 | -0.083 | -0.125 | -0.125 |
| `joint_accuracy` | 0.396 | 0.458 | 0.417 | 0.271 | -0.125 | -0.188 | -0.146 |
| `coverage` | 0.958 | 1.000 | 1.000 | 1.000 | +0.042 | +0.000 | +0.000 |
| `abstain_rate` | 0.042 | 0.000 | 0.000 | 0.000 | -0.042 | +0.000 | +0.000 |
| `error_rate` | 0.000 | 0.000 | 0.000 | 0.000 | +0.000 | +0.000 | +0.000 |

## Breakdown by Dev Membership Slice (Zero Gradients on All 24 Dev Prompts)

| Slice | n | Base Joint | R1 Joint | R2 Joint | Step-A Joint |
|---|---:|---:|---:|---:|---:|
| `r09_dev_packet` | 4 | 0.250 (1/4) | 0.500 (2/4) | 0.250 (1/4) | 0.250 (1/4) |
| `round2_dev_packet` | 4 | 0.000 (0/4) | 0.250 (1/4) | 0.250 (1/4) | 0.500 (2/4) |
| `unreviewed_dev` | 16 | 0.438 (7/16) | 0.438 (7/16) | 0.438 (7/16) | 0.250 (4/16) |

## Breakdown by Task & Failure Mode (24 Unique Dev Prompts)

| Task:Mode | n | Base Joint | R1 Joint | R2 Joint | Step-A Joint |
|---|---:|---:|---:|---:|---:|
| `pick_up_object:orientation_error` | 5 | 0.000 (0/5) | 0.200 (1/5) | 0.400 (2/5) | 0.400 (2/5) |
| `pick_up_object:position_error` | 4 | 0.750 (3/4) | 1.000 (4/4) | 0.500 (2/4) | 0.500 (2/4) |
| `transport_object:early_gripper_release` | 5 | 0.000 (0/5) | 0.000 (0/5) | 0.000 (0/5) | 0.000 (0/5) |
| `transport_object:inadequate_grip_strength` | 5 | 0.000 (0/5) | 0.000 (0/5) | 0.000 (0/5) | 0.000 (0/5) |
| `transport_object:position_error` | 5 | 1.000 (5/5) | 1.000 (5/5) | 1.000 (5/5) | 0.600 (3/5) |

## Paired Transitions (Joint Accuracy)

- **Base → Step-A**: `+3` improved, `-4` regressed (`improved=['pick_up_object/000135', 'pick_up_object/000330', 'pick_up_object/000474']`, `regressed=['pick_up_object/000146', 'pick_up_object/000379', 'transport_object/000026', 'transport_object/000171']`)
- **Round-1 → Step-A**: `+2` improved, `-5` regressed (`improved=['pick_up_object/000330', 'pick_up_object/000474']`, `regressed=['pick_up_object/000005', 'pick_up_object/000146', 'pick_up_object/000379', 'transport_object/000026', 'transport_object/000171']`)
- **Round-2 → Step-A**: `+2` improved, `-4` regressed (`improved=['pick_up_object/000010', 'pick_up_object/000330']`, `regressed=['pick_up_object/000005', 'pick_up_object/000146', 'transport_object/000026', 'transport_object/000171']`)
