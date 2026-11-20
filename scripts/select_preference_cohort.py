#!/usr/bin/env python
"""Select prospective fitting train/dev pairs within their existing groups.

This reads token audits and split identities, never test BTs or predictions.
The result is not reviewed data and cannot qualify optimizer execution.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys


def fingerprint(path):
    path = Path(path)
    return {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'size_bytes': path.stat().st_size}


def select_cohort(handoff, audits, *, context_tokens=65536, reserved_output_tokens=2048,
                  train_groups_per_task=4, dev_groups_per_task=1, max_pairs=100):
    handoff = Path(handoff)
    if context_tokens <= reserved_output_tokens or min(train_groups_per_task, dev_groups_per_task, max_pairs) < 1:
        raise ValueError('invalid cohort limits')
    dataset = json.loads((handoff / 'dataset_manifest.json').read_text())
    if dataset.get('release_status') != 'certified':
        raise ValueError('study cohort requires a certified dataset')
    task_pairs = {task: json.loads((handoff / 'tasks' / f'{task}.json').read_text())['pairs']
                  for task in ('pick_up_object', 'transport_object')}
    rows = {}
    for path in audits:
        audit = json.loads(Path(path).read_text())
        for source in audit['inputs']:
            if fingerprint(source['path']) != {k: source[k] for k in ('sha256', 'size_bytes')}:
                raise ValueError('token audit input changed')
        for r in audit['rows']:
            if r['model_variant'] != 'main' or r['serialization'] != 'telemetry_columnar_v1':
                continue
            if r['split'] not in ('train', 'dev'):
                raise ValueError('test rows cannot enter prospective preference selection')
            key = (r['task'], r['pair_id'])
            if key in rows:
                raise ValueError('duplicate main token audit row')
            source = task_pairs[r['task']].get(r['pair_id'])
            if not source or (source['split'], str(source['initial_condition_id'])) != (r['split'], str(r['initial_condition_id'])):
                raise ValueError('token audit group/split differs from frozen handoff')
            if r['status'] != 'counted' or type(r.get('input_tokens')) is not int:
                raise ValueError('unmeasured token audit row')
            rows[key] = r
    expected = {(task, pid) for task, pairs in task_pairs.items() for pid, r in pairs.items() if r['split'] in ('train', 'dev')}
    if set(rows) != expected:
        raise ValueError('cohort selection requires complete train/dev main token audits')
    selected, group_report = [], []
    for split, n_groups in (('train', train_groups_per_task), ('dev', dev_groups_per_task)):
        for task, pairs in task_pairs.items():
            groups = defaultdict(list)
            for pid, source in pairs.items():
                if source['split'] == split:
                    groups[str(source['initial_condition_id'])].append(pid)
            candidates = []
            for group, ids in groups.items():
                fitting = sorted(pid for pid in ids if rows[task, pid]['input_tokens'] + reserved_output_tokens <= context_tokens)
                modes = {pairs[pid]['failure_mode'] for pid in fitting}
                candidates.append((group, ids, fitting, modes))
            # Deterministic, prospective selection uses coverage and lengths,
            # without reading model outputs, human decisions, or test data.
            candidates.sort(key=lambda x: (-len(x[3]), -len(x[2]), x[0]))
            for group, ids, fitting, modes in candidates[:n_groups]:
                if not fitting:
                    continue
                group_report.append({'task': task, 'split': split, 'initial_condition_id': group,
                                     'total_pairs': len(ids), 'selected_pairs': len(fitting),
                                     'complete': len(fitting) == len(ids),
                                     'excluded_pair_ids': sorted(set(ids) - set(fitting)),
                                     'failure_modes': sorted(modes)})
                for pid in fitting:
                    r = rows[task, pid]
                    selected.append({k: r[k] for k in ('task', 'pair_id', 'split', 'initial_condition_id', 'input_tokens', 'prompt_sha256')})
    if len(selected) > max_pairs:
        raise ValueError('selected groups exceed declared pair cap; reduce group targets explicitly')
    return {'schema_version': 1, 'kind': 'prospective_preference_cohort',
            'dataset_manifest_sha256': fingerprint(handoff / 'dataset_manifest.json')['sha256'],
            'scope': 'fitting_pairs_within_existing_train_dev_groups',
            'synthetic': False, 'human_review_complete': False, 'gpu_training_qualified': False,
            'test_data_used': False, 'timing_calibration': 'pending_genuine_reviewer_measurements',
            'selection_policy': 'more_modes_then_more_fitting_pairs_then_lexical_condition_id_v1',
            'context_tokens': context_tokens, 'reserved_output_tokens': reserved_output_tokens,
            'audit_files': {str(Path(p).resolve()): fingerprint(p) for p in audits},
            'counts': dict(Counter(r['split'] for r in selected)), 'groups': group_report, 'pairs': selected}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--handoff', type=Path, required=True)
    p.add_argument('--audits', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--context-tokens', type=int, default=65536)
    p.add_argument('--reserved-output-tokens', type=int, default=2048)
    p.add_argument('--train-groups-per-task', type=int, default=4)
    p.add_argument('--dev-groups-per-task', type=int, default=1)
    p.add_argument('--max-pairs', type=int, default=100)
    a = vars(p.parse_args(argv)); output = a.pop('output')
    try:
        if output.exists() or output.is_symlink():
            raise ValueError('cohort output must be absent')
        report = select_cohort(**a)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f'error: {e}', file=sys.stderr); return 2
    print(json.dumps({'counts': report['counts'], 'groups': len(report['groups'])})); return 0


if __name__ == '__main__':
    raise SystemExit(main())
