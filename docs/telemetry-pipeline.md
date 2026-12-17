# Telemetry format and pipeline

## Run the simulator

From the repository root, activate the Python environment used for the [CPU checks](../README.md#reproduce-the-held-out-summary). Install the simulator and fetch the pinned MuJoCo Menagerie submodule for the Franka Emika Panda model.

```bash
python -m pip install -e '.[sim]'
git submodule update --init --recursive
```

On macOS, launch the interactive viewer with `mjpython -m telemetry_reasoning.sim.viewer`. The versioned [sample pair](../data/sample/) provides an example of the CSV and behavior-tree formats.

## Data contract

Task templates are `pick_up_object` → `approach`, `align`, `grasp`, `lift`, and
`transport_object` → `maintain_grasp`, `move_along_path`, `reach_target`.
Failure modes are `position_error`, `orientation_error`,
`inadequate_grip_strength`, `early_gripper_release`, and `excessive_speed`.

- CSV headers match the Pydantic field names exactly. Vectors occupy JSON array
  cells (CSV-quoted as needed), rather than separate component columns.
- Timestamps are seconds, strictly increasing at 0.02 s intervals in raw runs.
  Compressed samples retain their original timestamps and have variable gaps.
- Joint arrays have the same nonzero length within a row and throughout paired
  runs. Joint positions use radians, velocities rad/s, and torques N m.
- `ee_pos`, `obj_pos`, and `obj_vel` have three components in x/y/z order;
  positions use meters and velocity m/s. Quaternions have four components in
  **w/x/y/z** order. Producers should emit normalized quaternions with consistent
  signs; storage validates shape and finiteness, not quaternion normalization.
- `gripper_state` is normalized closure in [0, 1], with 0=open and 1=closed.
  `gripper_force` and `contact_force` are nonnegative scalar magnitudes in N.
- Metadata has `pair_id`, `task`, `success_file`, `failure_file`, `failed_subtask`,
  `failure_mode`, `perturbation_param`, `perturbation_value`, and `seed`.
  Pair IDs are strings (preserving `"000"`), file paths resolve relative to the
  supplied data directory, perturbation values are finite numbers, and seeds
  are nonnegative integers. A perturbation value uses its parameter's units.
- Unknown fields, invalid enums, malformed vector shapes, non-finite values,
  duplicate timestamps, and incorrect logging cadence are rejected.

The paired BT nests `metadata`, `overall_goal`, and ordered `subtasks`. Each node
contains its `subtask`, semantic `metadata` (`subgoal_name`, `action_description`),
`success_samples`, `failure_samples`, observation/end states, and divergence
availability. Successes cover the complete template; failures cover a nonempty
ordered prefix. Every expected node remains present, with `failure_samples: []`
for an unobserved suffix. `failure_observation_status` is `observed` or
`not_observed`; `failure_segment_end` is `transitioned`, `trace_end`, or null
for an unobserved stage. These states describe observation, not physical success.
`divergence_status` distinguishes `uncomputed`, `computed`, and `not_comparable`.
A null divergence object never means zero. Computed divergence provides
`first_divergence_timestamp` and per-feature `max_abs_deltas`. Alignment and
metric semantics are documented in the [parser handoff](../src/telemetry_reasoning/parser/README.md).

```python
from pathlib import Path
from telemetry_reasoning.schemas import PairedBehaviorTree

tree = PairedBehaviorTree.model_validate_json(
    Path("data/sample/pair_000_bt.json").read_text()
)
baseline_1_and_2 = tree.to_failure_only()
baseline_3 = tree.to_paired_without_divergence()
main_model = tree.to_full_paired()
json_schema = PairedBehaviorTree.model_json_schema()
```

These views retain task semantics but omit ground-truth failure labels,
perturbations, filenames, and seeds. Use `model_dump()` / `model_dump_json()`
for dataset storage, and the view helpers for model inputs.

Baseline 1 applies failure-only rules for all five modes and abstains when
observable evidence is ambiguous or unavailable. Its excessive-speed rule uses
end-effector displacement divided by actual elapsed time between retained
observations (m/s), with persistence and direction checks within a stage.
The configured speed limit is provisional and requires producer calibration.
These interval averages cannot recover unseen peaks or a command multiplier,
and a detected limit violation does not establish physical causality.

## Compression

For each consecutive subtask segment, retain endpoints and up to `k=5` uniformly
spaced interior observations. Interior indices are the rounded interior points
of `linspace(0, n-1, k+2)` after capping k at `n-2`. Whenever a feature's adjacent
absolute change **exceeds** its threshold, retain `t-1`, `t`, and `t+1`, where t
is the later row. Vector comparisons use the largest absolute component change,
including quaternion components (not an angular distance). Clip neighbors to the
segment, deduplicate indices, and return them chronologically.

Thresholds in `configs/default.yaml` are initial mock-data values, not values
specified by the proposal or calibrated on real runs. Omitted features do not
trigger events; `k=0` disables uniform interior sampling. Events may retain more
than seven samples, or even the whole segment. Short segments keep all available
rows when k exceeds their interior count.

The compressor keeps separate visits to repeated subtask labels. BT construction
requires complete successes and accepts failure prefixes; skipped interior,
repeated, and reordered stages are rejected. Samples are matched by subtask name
under the complete task structure. Numerical alignment uses normalized progress
for stages followed by a transition and common elapsed time for the final
observed stage, without extrapolation. Unobserved stages are not comparable.
Divergence is an explicit second stage; parsing leaves observed stages
uncomputed. Enrichment computes maximum absolute component differences and
the first strict per-feature threshold crossing on the aligned comparison
grid. Its timestamp is expressed in the failure trace's time coordinate and
does not establish exact physical onset. Unobserved stages remain unavailable.

## Parse, enrich, predict, and evaluate

Run from the repository root after installation, with fresh output directories:

```bash
python scripts/generate_mock_pair.py --output-dir runs/manual-smoke/raw --seed 723
python scripts/parse_dataset.py --metadata runs/manual-smoke/raw/metadata.csv --data-dir runs/manual-smoke/raw --config configs/parser.yaml --output-dir runs/manual-smoke/bt
python scripts/enrich_divergence.py --bt-dir runs/manual-smoke/bt --config configs/divergence.yaml --output-dir runs/manual-smoke/enriched-bt
python scripts/run_baseline.py --bt-dir runs/manual-smoke/enriched-bt --config configs/rules.yaml --output runs/manual-smoke/baseline_1.jsonl
python scripts/run_llm.py --bt-dir runs/manual-smoke/enriched-bt --config configs/llm.yaml --variants baseline_2 baseline_3 main --backend stub --output-dir runs/manual-smoke/llm
python scripts/evaluate.py --metadata runs/manual-smoke/raw/metadata.csv --predictions runs/manual-smoke/baseline_1.jsonl runs/manual-smoke/llm/baseline_2.jsonl runs/manual-smoke/llm/baseline_3.jsonl runs/manual-smoke/llm/main.jsonl --bt-dir runs/manual-smoke/enriched-bt --run-manifest runs/manual-smoke/baseline_1.manifest.json runs/manual-smoke/llm/run_manifest.json --config configs/eval.yaml --output-dir runs/manual-smoke/eval
python scripts/plot_telemetry.py --data-dir runs/manual-smoke/raw --bt-dir runs/manual-smoke/enriched-bt --output-dir runs/manual-smoke/plots
```

The integration smoke runs this sequence with acceptance assertions. Keep task
outputs separate for the archived release because task-local pair IDs overlap.
Never pass storage `model_dump()` output to a predictor: use the model-view
helpers so labels, perturbations, source paths, and seeds stay out of inputs.
