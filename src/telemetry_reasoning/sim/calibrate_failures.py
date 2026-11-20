"""Calibrate the proposed, versioned failure catalogue on physical measurements.

Controller outcomes, physical outcomes, activation, prehistory and disagreements
are reported separately. A bounded --pilot is never production qualification.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import sys
from uuid import uuid4

from telemetry_reasoning.schemas import Task
from telemetry_reasoning.sim.calibration_candidates import DEFAULT_CATALOGUE, RELEASE_MODES, candidates_for, config_dict
from telemetry_reasoning.sim.outcomes import assess_terminal_outcome
from telemetry_reasoning.sim.producer import (atomic_output, bind_producer_context, digest, fingerprint_inputs, pair_acceptance, producer_inputs,
                                             valid_telemetry, verify_inputs, write_json)

ROOT = Path(__file__).resolve().parents[3]


def run_episode(**kwargs):
    from telemetry_reasoning.sim.runner import run_episode as execute
    return execute(**kwargs)


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def validate_arguments(conditions, seed, spread, threshold):
    if (type(conditions) is not int or conditions < 1 or type(seed) is not int or seed < 0
            or not math.isfinite(spread) or spread < 0
            or not math.isfinite(threshold) or not 0 < threshold <= 1):
        raise ValueError('conditions must be positive, seed/spread nonnegative finite, threshold in (0,1]')


def run_calibration(task, conditions, seed, spread, threshold, output, verbose=False, *,
                    catalogue=DEFAULT_CATALOGUE, pilot=False, invocation=None, published_output=None):
    validate_arguments(conditions, seed, spread, threshold)
    task = Task(task)
    candidates, catalogue_info = candidates_for(task, catalogue, pilot=pilot)
    inputs = producer_inputs(invocation=invocation or sys.argv, config_paths=[catalogue], parameters={
        'task': task.value, 'conditions': conditions, 'seed': seed, 'spread_m': spread,
        'threshold': threshold, 'pilot': pilot, 'catalogue': catalogue_info,
        'selected_candidate_ids': [c.candidate_id for c in candidates]})
    with atomic_output(output) as staged:
        write_json(staged / 'producer_inputs.json', inputs)
        (staged / 'candidate_catalogue.json').write_bytes(Path(catalogue).read_bytes())
        episodes = staged / 'episodes.jsonl'
        nominals, valid = {}, []
        for condition in range(conditions):
            verify_inputs(inputs)
            nominal = run_episode(task=task, seed=seed, initial_condition_id=condition, spread=spread)
            bind_producer_context(nominal, inputs)
            physical = assess_terminal_outcome(task, nominal.diagnostics.get('terminal_state'))
            ok = nominal.task_succeeded and valid_telemetry(task, nominal, complete=True) and physical['status'] == 'succeeded'
            nominals[condition] = nominal
            if ok:
                valid.append(condition)
            with episodes.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps({'role': 'nominal', 'condition_id': condition, 'eligible': ok,
                                         'physical_outcome_recomputed': physical, 'diagnostics': nominal.diagnostics}, allow_nan=False) + '\n')
            if verbose:
                print(f'[{task.value}] nominal {condition}: controller={nominal.task_succeeded} physical={physical["status"]}', flush=True)
        if not valid:
            raise RuntimeError(f'{task.value}: no independently successful nominal conditions')
        results, details = [], []
        for index, candidate in enumerate(candidates, 1):
            config = candidate.config
            counts = defaultdict(int)
            reasons = defaultdict(int)
            for condition in valid:
                verify_inputs(inputs)
                result = run_episode(task=task, seed=seed, initial_condition_id=condition, failure=config, spread=spread)
                bind_producer_context(result, inputs)
                check = pair_acceptance(task, nominals[condition], result)
                active = (result.diagnostics.get('failure') or {}).get('activated') is True
                physical = check['physical_outcomes']['injected']['status']
                counts['activated'] += int(active)
                counts['controller_failures'] += int(not result.task_succeeded)
                counts['physical_failures'] += int(physical == 'failed')
                counts['physical_unknown'] += int(physical == 'unknown')
                counts['activated_physical_failures'] += int(active and physical == 'failed')
                counts['accepted_pairs'] += int(check['accepted'])
                counts['disagreements'] += int(check['controller_physical_disagreement']['injected'])
                reasons[check['rejection_reason'] or 'accepted'] += 1
                detail = {'task': task.value, 'candidate_id': candidate.candidate_id, **config_dict(config),
                          'condition_id': condition, 'activated': active,
                          'controller_failed': not result.task_succeeded, 'physical_status': physical,
                          'controller_physical_disagreement': check['controller_physical_disagreement']['injected'],
                          'accepted_pair': check['accepted'], 'rejection_reason': check['rejection_reason']}
                details.append(detail)
                with episodes.open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps({'role': 'injected', **detail, 'acceptance': check,
                                             'diagnostics': result.diagnostics}, allow_nan=False) + '\n')
            n = len(valid)
            rate = counts['accepted_pairs'] / n
            row = {'task': task.value, 'candidate_id': candidate.candidate_id, **config_dict(config),
                   'magnitude_unit': candidate.magnitude_unit, 'delay_unit': 's',
                   'catalogue_sha256': catalogue_info['sha256'], 'tested': n, **dict(counts),
                   'activation_rate': counts['activated'] / n,
                   'controller_failure_rate': counts['controller_failures'] / n,
                   'physical_failure_rate': counts['physical_failures'] / n,
                   'failure_rate': rate, 'failure_rate_given_activation': counts['activated_physical_failures'] / counts['activated'] if counts['activated'] else 0.,
                   'meets_threshold': rate >= threshold,
                   'release_eligible': config.mode in RELEASE_MODES,
                   'production_qualified': config.mode in RELEASE_MODES and not pilot and conditions == 50 and len(valid) == 50 and rate >= threshold,
                   'acceptance_version': inputs['acceptance_criteria'], 'rejection_counts': json.dumps(dict(reasons), sort_keys=True)}
            results.append(row)
            print(f'[{task.value} {index}/{len(candidates)}] {candidate.candidate_id}: activated={counts["activated"]}/{n}, physical_failed={counts["physical_failures"]}/{n}, accepted={counts["accepted_pairs"]}/{n}', flush=True)
        groups = defaultdict(list)
        for row in results:
            groups[(row['subtask'], row['mode'], row['axis'])].append(row)
        recommendations = []
        for _key, rows in sorted(groups.items()):
            eligible = [r for r in rows if r['meets_threshold']]
            selected = min(eligible, key=lambda r: (r['magnitude'], r['candidate_id'])) if eligible else min(rows, key=lambda r: (-r['failure_rate'], r['magnitude'], r['candidate_id']))
            recommendations.append({**selected, 'reliable': selected['production_qualified']})
        write_csv(staged / 'calibration_results.csv', results)
        write_csv(staged / 'calibration_episodes.csv', details)
        write_csv(staged / 'recommended_configs.csv', recommendations)
        verify_inputs(inputs)
        summary = {'calibration_version': 2, 'task': task.value, 'seed': seed, 'spread_m': spread,
                   'conditions_requested': conditions, 'valid_nominal_conditions': len(valid),
                   'threshold': threshold, 'pilot': pilot, 'catalogue': catalogue_info,
                   'producer_inputs_sha256': digest(inputs), 'configurations_tested': len(results),
                   'reliable_configurations': sum(r['production_qualified'] for r in results),
                   'recommended_configurations': len(recommendations),
                   'reliable_recommendations': sum(r['reliable'] for r in recommendations),
                   'controller_physical_disagreements': sum(r['disagreements'] for r in results),
                   'historical_calibration_recovered': False,
                   'released_modes': [mode.value for mode in RELEASE_MODES],
                   'artifact_files': {path.name: fingerprint_inputs([path])[str(path.resolve())]
                                      for path in staged.iterdir() if path.name != 'run_status.json'},
                   'output': str(Path(published_output or output).resolve())}
        write_json(staged / 'summary.json', summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['pickup', 'transport', 'all'], default='all')
    parser.add_argument('--conditions', type=int, default=50)
    parser.add_argument('--seed', type=int, default=723)
    parser.add_argument('--spread', type=float, default=.015)
    parser.add_argument('--threshold', type=float, default=.9)
    parser.add_argument('--catalogue', type=Path, default=DEFAULT_CATALOGUE)
    parser.add_argument('--pilot', action='store_true', help='First candidate per mode; cannot produce qualified recommendations')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args(argv)
    try:
        validate_arguments(args.conditions, args.seed, args.spread, args.threshold)
        # Validate the entire catalogue before loading optional physics.
        candidates_for(Task.PICK_UP_OBJECT, args.catalogue)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    root = args.output or ROOT / 'outputs/calibration' / f'batch_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}'
    tasks = list(Task) if args.task == 'all' else [Task.PICK_UP_OBJECT if args.task == 'pickup' else Task.TRANSPORT_OBJECT]
    with atomic_output(root) as staged:
        for task in tasks:
            run_calibration(task, args.conditions, args.seed, args.spread, args.threshold,
                            staged / task.value, args.verbose, catalogue=args.catalogue, pilot=args.pilot,
                            published_output=root / task.value,
                            invocation=[sys.executable, '-m', 'telemetry_reasoning.sim.calibrate_failures',
                                        *(argv if argv is not None else sys.argv[1:])])
    print(f'Calibration output: {root}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
