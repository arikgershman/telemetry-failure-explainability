
"""Generate balanced, paired success/failure telemetry datasets.

For 500 pairs per task:
- Exactly 50 initial conditions
- Exactly 10 accepted pairs per initial condition
- Exactly 125 accepted pairs per failure mode
- Nominal and failed runs share identical initial conditions
"""

import argparse
import csv
import json
import math
import sys
import random
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from telemetry_reasoning.io import (
    write_metadata_csv,
    write_telemetry_csv,
)
from telemetry_reasoning.schemas import (
    FailureMode,
    MetadataRow,
    Subtask,
    Task,
)
from telemetry_reasoning.sim.failures import FailureConfig
from telemetry_reasoning.sim.calibration_candidates import DEFAULT_CATALOGUE, UNITS, config_dict, load_catalogue, validate_candidate
from telemetry_reasoning.sim.producer import (atomic_output, bind_producer_context, digest, fingerprint_inputs, pair_acceptance, producer_inputs, verify_inputs, write_json)

ROOT = Path(__file__).resolve().parents[3]


def run_episode(**kwargs):
    from telemetry_reasoning.sim.runner import run_episode as execute
    return execute(**kwargs)


OUTPUT_ROOT = ROOT / "outputs" / "dataset"
NUM_INITIAL_CONDITIONS = 50

DATASET_MODES = (
    FailureMode.POSITION_ERROR,
    FailureMode.ORIENTATION_ERROR,
    FailureMode.INADEQUATE_GRIP_STRENGTH,
    FailureMode.EARLY_GRIPPER_RELEASE,
)


class CalibratedConfigurations(defaultdict):
    def __init__(self, calibration_paths, catalogue):
        super().__init__(lambda: defaultdict(list))
        self.calibration_paths = list(calibration_paths)
        self.config_paths = [catalogue]


def load_calibrated_configs(paths, threshold=0.9, catalogue=DEFAULT_CATALOGUE):
    """Load only fully qualified new physical calibration, never legacy labels."""
    if not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError('threshold must be finite and in (0, 1]')
    candidates, info = load_catalogue(catalogue)
    indexed = {c.candidate_id: c for c in candidates}
    evidence_paths = []
    by_task = CalibratedConfigurations(evidence_paths, Path(catalogue))
    for path in map(Path, paths):
        summary_path, inputs_path = path.parent / 'summary.json', path.parent / 'producer_inputs.json'
        summary, inputs = json.loads(summary_path.read_text()), json.loads(inputs_path.read_text())
        status = json.loads((path.parent / 'run_status.json').read_text())
        if (status.get('status') != 'completed' or summary.get('calibration_version') != 2
                or summary.get('pilot') is not False or summary.get('conditions_requested') != 50
                or summary.get('valid_nominal_conditions') != 50
                or summary.get('producer_inputs_sha256') != digest(inputs)
                or summary.get('catalogue', {}).get('sha256') != info['sha256']):
            raise ValueError('calibration is incomplete, unbound, pilot, or not qualified on all 50 conditions')
        artifacts = summary.get('artifact_files', {})
        required = {'producer_inputs.json', 'candidate_catalogue.json', 'episodes.jsonl',
                    'recommended_configs.csv', 'calibration_results.csv', 'calibration_episodes.csv'}
        if set(artifacts) != required:
            raise ValueError('calibration artifact inventory is incomplete')
        for name, expected in artifacts.items():
            actual = fingerprint_inputs([path.parent / name])
            if next(iter(actual.values())) != expected:
                raise ValueError(f'calibration artifact hash mismatch: {name}')
        evidence_paths.extend([path, summary_path, inputs_path, path.parent / 'candidate_catalogue.json',
                               path.parent / 'calibration_results.csv', path.parent / 'calibration_episodes.csv',
                               path.parent / 'episodes.jsonl', path.parent / 'run_status.json'])
        for evidence in evidence_paths:
            if not evidence.is_file():
                raise ValueError(f'missing calibration input: {evidence}')
        with path.open(newline='', encoding='utf-8') as stream:
            for row in csv.DictReader(stream):
                if (row.get('production_qualified') != 'True' or row.get('reliable') != 'True'
                        or row.get('acceptance_version') != inputs['acceptance_criteria']):
                    continue
                candidate = indexed.get(row['candidate_id'])
                if candidate is None or row.get('catalogue_sha256') != info['sha256']:
                    raise ValueError('calibration candidate is not bound to the selected catalogue')
                task, mode = Task(row['task']), FailureMode(row['mode'])
                config = FailureConfig(mode=mode, subtask=Subtask(row['subtask']), magnitude=float(row['magnitude']),
                                       delay_s=float(row['delay_s']), axis=int(row['axis']))
                validate_candidate(task, config, magnitude_unit=row['magnitude_unit'], delay_unit=row['delay_unit'])
                if task != candidate.task or config != candidate.config:
                    raise ValueError('calibration configuration differs from candidate catalogue')
                rates = [float(row[name]) for name in ('failure_rate', 'activation_rate')]
                if any(not math.isfinite(rate) or not 0 <= rate <= 1 for rate in rates):
                    raise ValueError('calibration rates must be finite and in [0, 1]')
                if mode in DATASET_MODES and min(rates) >= threshold and config not in by_task[task][mode]:
                    by_task[task][mode].append(config)
    by_task.calibration_paths = evidence_paths
    return by_task


def build_schedule(pairs, seed):
    """Assign a fixed condition and failure mode to every dataset slot.

    For 500 pairs:
        50 conditions x 10 repetitions
        4 modes x 125 pairs

    A rejected injection never changes the slot's condition or mode.
    """
    if pairs < 1:
        raise ValueError("pairs must be positive")

    condition_count = min(NUM_INITIAL_CONDITIONS, pairs)

    if pairs % condition_count != 0:
        raise ValueError(
            f"pairs={pairs} cannot be evenly distributed across "
            f"{condition_count} initial conditions"
        )

    if pairs % len(DATASET_MODES) != 0:
        raise ValueError(
            f"pairs must be divisible by {len(DATASET_MODES)} "
            "for exact failure-mode balance"
        )

    repetitions = pairs // condition_count

    # Every condition occurs exactly 'repetitions' times.
    conditions = [
        condition
        for condition in range(condition_count)
        for _ in range(repetitions)
    ]

    # Every failure mode occurs exactly pairs/4 times.
    modes = [
        DATASET_MODES[i % len(DATASET_MODES)]
        for i in range(pairs)
    ]

    # Randomize slot ordering without changing quotas.
    schedule = list(zip(conditions, modes))
    random.Random(seed).shuffle(schedule)

    return schedule


def perturbation_parameter(mode):
    return {
        FailureMode.POSITION_ERROR: "position_offset_m",
        FailureMode.ORIENTATION_ERROR: "orientation_offset_rad",
        FailureMode.INADEQUATE_GRIP_STRENGTH: "gripper_ctrl_min",
        FailureMode.EARLY_GRIPPER_RELEASE: "release_command",
    }[mode]


def generate(task, pairs, seed, max_attempts, output, spread, calibrated, *, invocation=None):
    if (type(max_attempts) is not int or max_attempts < 1 or type(seed) is not int or seed < 0
            or not math.isfinite(spread) or spread < 0):
        raise ValueError('attempts must be positive and seed/spread finite nonnegative')
    for mode, configs in calibrated.get(Task(task), {}).items():
        for config in configs:
            if config.mode != mode:
                raise ValueError('calibrated mode/config mismatch')
            validate_candidate(task, config, magnitude_unit=UNITS[mode])
    inputs = producer_inputs(invocation=invocation or sys.argv,
                            config_paths=getattr(calibrated, 'config_paths', ()),
                            calibration_paths=getattr(calibrated, 'calibration_paths', ()),
                            parameters={'task': Task(task).value, 'pairs': pairs, 'seed': seed,
                                        'max_attempts': max_attempts, 'spread_m': spread,
                                        'calibrated_configurations': {m.value: [config_dict(c) for c in cs]
                                                                     for m, cs in calibrated.get(Task(task), {}).items()},
                                        'schedule': [(c, m.value) for c, m in build_schedule(pairs, seed + (0 if Task(task) == Task.PICK_UP_OBJECT else 1))],
                                        'release_modes': [m.value for m in DATASET_MODES]})
    with atomic_output(output) as staged:
        write_json(staged / 'producer_inputs.json', inputs)
        _generate(task, pairs, seed, max_attempts, staged, spread, calibrated, inputs)
        verify_inputs(inputs)


def _generate(task, pairs, seed, max_attempts, output, spread, calibrated, inputs):
    task = Task(task)

    available = calibrated.get(task, {})

    for mode in DATASET_MODES:
        if not available.get(mode):
            raise ValueError(
                f"{task.value}: no reliable configurations "
                f"for {mode.value}"
            )

    schedule = build_schedule(
        pairs,
        seed + (0 if task == Task.PICK_UP_OBJECT else 1),
    )

    output.mkdir(parents=True, exist_ok=True)
    (output / "success").mkdir(exist_ok=True)
    (output / "failure").mkdir(exist_ok=True)

    rng = random.Random(
        seed + (0 if task == Task.PICK_UP_OBJECT else 1)
    )

    metadata = []
    rejects = Counter()
    accepted_by_condition = Counter()
    accepted_by_mode = Counter()

    attempts = 0

    diagnostics_path = output / "diagnostics.jsonl"

    for slot, (condition_id, mode) in enumerate(schedule):
        accepted = False

        # The condition and failure mode are fixed for this slot.
        # Only the calibrated configuration can change on retry.
        while attempts < max_attempts:
            attempts += 1

            config = rng.choice(available[mode])

            nominal = run_episode(
                task=task,
                seed=seed,
                initial_condition_id=condition_id,
                spread=spread,
            )

            bind_producer_context(nominal, inputs)
            verify_inputs(inputs)
            from telemetry_reasoning.sim.outcomes import assess_terminal_outcome
            nominal_physical = assess_terminal_outcome(task, nominal.diagnostics.get('terminal_state'))
            if (not nominal.task_succeeded or not nominal.diagnostics.get('complete_subtasks')
                    or nominal_physical['status'] != 'succeeded'):
                rejects['nominal_failed'] += 1
                with (output / 'attempts.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps({'attempt': attempts, 'slot': slot, 'condition_id': condition_id,
                                             'mode': mode.value, 'accepted': False, 'rejection_reason': 'nominal_failed',
                                             'nominal': nominal.diagnostics, 'physical_outcome_recomputed': nominal_physical}) + '\n')
                raise RuntimeError(f'{task.value}: nominal episode failed for condition {condition_id}. Cannot guarantee the requested condition coverage.')

            injected = run_episode(
                task=task,
                seed=seed,
                initial_condition_id=condition_id,
                failure=config,
                spread=spread,
            )

            verify_inputs(inputs)
            bind_producer_context(injected, inputs)
            acceptance = pair_acceptance(task, nominal, injected)
            with (output / 'attempts.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps({'attempt': attempts, 'slot': slot, 'condition_id': condition_id,
                                         'mode': mode.value, 'failure_config': {**asdict(config), 'mode': config.mode.value, 'subtask': config.subtask.value},
                                         'acceptance': acceptance, 'nominal': nominal.diagnostics,
                                         'injected': injected.diagnostics}, allow_nan=False) + '\n')
            if not acceptance['accepted']:
                rejects[acceptance['rejection_reason']] += 1
                continue

            pair_id = f"{slot:06d}"

            success_rel = f"success/{pair_id}.csv"
            failure_rel = f"failure/{pair_id}.csv"

            write_telemetry_csv(
                output / success_rel,
                nominal.rows,
            )

            write_telemetry_csv(
                output / failure_rel,
                injected.rows,
            )

            metadata.append(
                MetadataRow(
                    pair_id=pair_id,
                    task=task,
                    success_file=success_rel,
                    failure_file=failure_rel,
                    failed_subtask=config.subtask,
                    failure_mode=config.mode,
                    perturbation_param=perturbation_parameter(
                        config.mode
                    ),
                    perturbation_value=float(config.magnitude),
                    seed=seed,
                )
            )

            diagnostic = {
                "pair_id": pair_id,
                "acceptance": acceptance,
                "producer_inputs_sha256": digest(inputs),
                "initial_condition_id": condition_id,
                "failure_config": {
                    **asdict(config),
                    "mode": config.mode.value,
                    "subtask": config.subtask.value,
                },
                "nominal": nominal.diagnostics,
                "injected": injected.diagnostics,
                "failure_trace_is_partial": (
                    not injected.diagnostics["complete_subtasks"]
                ),
            }

            with diagnostics_path.open(
                "a", encoding="utf-8"
            ) as f:
                f.write(json.dumps(diagnostic) + "\n")

            accepted_by_condition[condition_id] += 1
            accepted_by_mode[mode.value] += 1

            accepted = True

            print(
                f"[{task.value}] accepted "
                f"{len(metadata)}/{pairs}, "
                f"attempts={attempts}, "
                f"condition={condition_id}, "
                f"mode={mode.value}, "
                f"stage={config.subtask.value}"
            )

            break

        if not accepted:
            break

    if metadata:
        write_metadata_csv(
            output / "metadata.csv",
            metadata,
        )

    expected_condition_count = min(
        NUM_INITIAL_CONDITIONS, pairs
    )

    expected_per_condition = (
        pairs // expected_condition_count
    )

    expected_per_mode = (
        pairs // len(DATASET_MODES)
    )

    condition_coverage_valid = (
        len(accepted_by_condition) == expected_condition_count
        and all(
            accepted_by_condition[i] == expected_per_condition
            for i in range(expected_condition_count)
        )
    )

    mode_balance_valid = all(
        accepted_by_mode[mode.value] == expected_per_mode
        for mode in DATASET_MODES
    )

    summary = {
        "task": task.value,
        "producer_input_version": 2,
        "producer_inputs_sha256": digest(inputs),
        "acceptance_criteria": inputs["acceptance_criteria"],
        "requested_pairs": pairs,
        "accepted_pairs": len(metadata),
        "attempts": attempts,
        "rejected": dict(rejects),
        "initial_conditions_used": len(accepted_by_condition),
        "expected_initial_conditions": expected_condition_count,
        "expected_pairs_per_condition": expected_per_condition,
        "accepted_by_condition": {
            str(i): accepted_by_condition[i]
            for i in range(expected_condition_count)
        },
        "accepted_by_mode": dict(accepted_by_mode),
        "condition_coverage_valid": condition_coverage_valid,
        "mode_balance_valid": mode_balance_valid,
    }

    (output / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))

    if len(metadata) != pairs:
        raise RuntimeError(
            f"{task.value}: generated only "
            f"{len(metadata)}/{pairs} pairs. "
            "Increase --max-attempts or inspect rejected attempts."
        )

    if not condition_coverage_valid:
        raise RuntimeError(
            f"{task.value}: initial-condition coverage failed"
        )

    if not mode_balance_valid:
        raise RuntimeError(
            f"{task.value}: failure-mode balance failed"
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--task",
        choices=["pickup", "transport", "all"],
        default="all",
    )

    parser.add_argument(
        "--pairs-per-task",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--max-attempts",
        type=int,
        default=10000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=723,
    )

    parser.add_argument(
        "--spread",
        type=float,
        default=0.015,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_ROOT,
    )

    parser.add_argument(
        "--calibration",
        type=Path,
        nargs="+",
        required=True,
        help="Paths to calibrated recommended_configs.csv files",
    )

    parser.add_argument(
        "--min-failure-rate",
        type=float,
        default=0.9,
    )

    parser.add_argument("--catalogue", type=Path, default=DEFAULT_CATALOGUE)

    args = parser.parse_args()

    if (
        args.pairs_per_task < 1
        or args.max_attempts < 1
        or args.seed < 0
        or not math.isfinite(args.spread) or args.spread < 0
    ):
        parser.error(
            "Invalid pairs, attempts, seed, or spread"
        )

    if not math.isfinite(args.min_failure_rate) or not 0 < args.min_failure_rate <= 1:
        parser.error(
            "--min-failure-rate must be in (0, 1]"
        )

    try:
        build_schedule(args.pairs_per_task, args.seed)
        calibrated = load_calibrated_configs(args.calibration, args.min_failure_rate, args.catalogue)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    batch_id = (
        f"batch_{datetime.now():%Y%m%d_%H%M%S}"
        f"_{uuid4().hex[:8]}"
    )

    folder = args.output / batch_id

    print(f"Dataset output: {folder}")

    tasks = (
        [Task.PICK_UP_OBJECT, Task.TRANSPORT_OBJECT]
        if args.task == "all"
        else [
            Task.PICK_UP_OBJECT
            if args.task == "pickup"
            else Task.TRANSPORT_OBJECT
        ]
    )

    with atomic_output(folder) as staged:
        for task in tasks:
            generate(task=task, pairs=args.pairs_per_task, seed=args.seed,
                     max_attempts=args.max_attempts, output=staged / task.value,
                     spread=args.spread, calibrated=calibrated,
                     invocation=[sys.executable, '-m', 'telemetry_reasoning.sim.dataset', *sys.argv[1:]])

    print(f"\nDataset generation complete: {folder}")


if __name__ == "__main__":
    main()
