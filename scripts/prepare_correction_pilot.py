#!/usr/bin/env python
"""Stage a bounded, unreviewed correction pilot from audited R05 train/dev sources.

This does not invent alternative answers, decisions, or a reviewed export.
An explicit review guide releases annotation, never target-GPU qualification.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from telemetry_reasoning.eval.review import check_sources, fingerprint, loads, read_jsonl
from telemetry_reasoning.experiments import load_cpu_tokenizer
from telemetry_reasoning.models.preference_review import export_preference_packet
from telemetry_reasoning.models.review_candidates import prepare_candidates
from telemetry_reasoning.models.training_data import _split_index
from telemetry_reasoning.models.training_qualification import _write
from render_review_ui import render_review_ui


def select_pilot(cohort, source_index, manifest, *, train_per_task=4, dev_per_task=2,
                 context_tokens=57344, reserved_output_tokens=2048):
    if (any(type(n) is not int or n < 1 for n in (train_per_task, dev_per_task, context_tokens, reserved_output_tokens))
            or not reserved_output_tokens < context_tokens <= 65536):
        raise ValueError('invalid pilot counts/context budget')
    declared, sources, dataset = (loads(Path(p).read_bytes()) for p in (cohort, source_index, manifest))
    if (declared.get('kind') != 'prospective_preference_cohort' or declared.get('synthetic') is not False
            or declared.get('test_data_used') is not False or dataset.get('release_status') != 'certified'
            or declared.get('dataset_manifest_sha256') != fingerprint(manifest)['sha256']
            or sources.get('status') != 'verified_actual_model_candidate_sources'
            or sources.get('source_cohort') != {k: fingerprint(cohort)[k] for k in ('sha256', 'size_bytes')}):
        raise ValueError('pilot requires exact certified train/dev cohort and audited actual sources')
    index = _split_index(dataset)
    rows = declared['pairs']
    keys = [(row['task'], row['pair_id']) for row in rows]
    records = sources['records']
    source_keys = [(row['task'], row['pair_id']) for row in records]
    if (len(set(keys)) != len(keys) or len(set(source_keys)) != len(source_keys)
            or set(keys) != set(source_keys) or sources.get('count') != len(records)
            or dict(Counter(row['split'] for row in rows)) != declared.get('counts')
            or sources.get('counts_by_split') != declared.get('counts')):
        raise ValueError('source/cohort coverage is incomplete or duplicated')
    by_key = dict(zip(source_keys, records))
    for row in rows:
        key = row['task'], row['pair_id']
        actual, source = index.get(key), by_key[key]
        if (actual is None or row['split'] not in ('train', 'dev')
                or (actual['split'], actual['initial_condition_id']) != (row['split'], str(row['initial_condition_id']))
                or (source['split'], str(source['initial_condition_id'])) != (row['split'], str(row['initial_condition_id']))
                or source.get('prompt_sha256') != row.get('prompt_sha256')
                or source.get('status') not in ('ok', 'abstain')
                or type(row.get('input_tokens')) is not int or row['input_tokens'] < 1):
            raise ValueError('pilot source changes an original train/dev identity, prompt or measurement')
    selected = []
    for split, count in (('train', train_per_task), ('dev', dev_per_task)):
        for task in ('pick_up_object', 'transport_object'):
            eligible = [r for r in rows if r['split'] == split and r['task'] == task
                        and r['input_tokens'] + reserved_output_tokens <= context_tokens]
            if len(eligible) < count:
                raise ValueError(f'insufficient fitting {split}/{task} items; do not silently unbalance the pilot')
            modes, statuses, groups = set(), set(), set()
            for _ in range(count):
                def rank(row):
                    key = row['task'], row['pair_id']
                    return (index[key]['failure_mode'] in modes, by_key[key]['status'] in statuses,
                            str(row['initial_condition_id']) in groups, row['input_tokens'], row['pair_id'])
                row = min(eligible, key=rank)
                eligible.remove(row)
                selected.append(dict(row))
                modes.add(index[row['task'], row['pair_id']]['failure_mode'])
                statuses.add(by_key[row['task'], row['pair_id']]['status'])
                groups.add(str(row['initial_condition_id']))
    coverage = []
    for task, condition in sorted({(r['task'], str(r['initial_condition_id'])) for r in selected}):
        members = {pair for (t, pair), v in index.items() if t == task and v['initial_condition_id'] == condition}
        included = {r['pair_id'] for r in selected if r['task'] == task and str(r['initial_condition_id']) == condition}
        split = next(r['split'] for r in selected if r['task'] == task and str(r['initial_condition_id']) == condition)
        coverage.append({'task': task, 'initial_condition_id': condition, 'split': split,
                         'total_pairs': len(members), 'selected_pairs': len(included),
                         'complete': members == included, 'excluded_pair_ids': sorted(members - included)})
    pilot = {**declared, 'context_tokens': context_tokens, 'reserved_output_tokens': reserved_output_tokens,
             'pairs': selected, 'counts': dict(Counter(r['split'] for r in selected)), 'groups': coverage,
             'selection_policy': 'per_task_split_new_mode_then_status_then_group_then_shorter_prompt_v1',
             'parent_cohort': fingerprint(cohort), 'diagnostic_feedback_applied': False,
             'review_protocol_status': 'draft_pending_diagnostic_feedback', 'human_review_complete': False,
             'gpu_training_qualified': False}
    selected_keys = {(r['task'], r['pair_id']) for r in selected}
    source_rows = [r for r in records if (r['task'], r['pair_id']) in selected_keys]
    return pilot, source_rows


def prepare_pilot(cohort, source_index, manifest, bt_dir, tokenizer_dir, output_dir, *,
                  train_per_task=4, dev_per_task=2, context_tokens=57344, reserved_output_tokens=2048,
                  review_guidance=None):
    output = Path(output_dir)
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(Path(bt_dir).resolve()):
        raise ValueError('pilot output must be fresh and outside the immutable BT input tree')
    pilot, records = select_pilot(cohort, source_index, manifest, train_per_task=train_per_task,
        dev_per_task=dev_per_task, context_tokens=context_tokens, reserved_output_tokens=reserved_output_tokens)
    guidance_source = fingerprint(review_guidance) if review_guidance is not None else None
    guidance = Path(review_guidance).read_text(encoding='utf-8') if guidance_source is not None else None
    if guidance is not None:
        if not guidance.strip():
            raise ValueError('review guidance must be nonempty')
        check_sources([guidance_source])
        pilot.update(review_protocol_status='ready_for_preference_annotation', diagnostic_feedback_applied=True,
                     review_guidance=guidance_source)
    output.mkdir(parents=True)
    receipt_path = output / 'preparation.json'
    receipt = {'status': 'preparing', 'human_decisions': 0, 'training_eligible': False,
               'qualified_for_project_training': False, 'test_data_used': False,
               'inputs': [fingerprint(p) for p in (cohort, source_index, manifest)]
                         + ([guidance_source] if guidance_source is not None else [])}
    _write(receipt_path, receipt)
    try:
        if guidance is not None:
            (output / 'REVIEW_INSTRUCTIONS.md').write_text(guidance, encoding='utf-8')
        _write(output / 'cohort.json', pilot)
        _write(output / 'source-index.json', {'status': 'verified_actual_model_candidate_sources',
            'count': len(records), 'counts_by_split': pilot['counts'], 'records': records,
            'parent_source_index': fingerprint(source_index),
            'source_cohort': {k: fingerprint(output / 'cohort.json')[k] for k in ('sha256', 'size_bytes')}})
        prepare_candidates(output / 'source-index.json', output / 'cohort.json', manifest, bt_dir,
                           output / 'candidate-preparation', review_mode='correction')
        scope = ('Small correction DPO pilot; supplied diagnostic-informed review guide: ' + guidance_source['sha256']
                 if guidance is not None else 'Draft small cumulative DPO pilot; pending diagnostic feedback.')
        export_preference_packet(bt_dir, output / 'candidate-preparation/candidates.jsonl', manifest,
            output / 'packet', scope=scope + ' Original train/dev groups retained with explicit partial coverage.',
            cohort=output / 'cohort.json', prompt_serialization='telemetry_columnar_v1',
            review_mode='correction', include_reference_labels=True)
        tokenizer, lock = load_cpu_tokenizer(tokenizer_dir)
        declarations = {(r['task'], r['pair_id']): r for r in pilot['pairs']}
        private = {r['item_id']: r for r in read_jsonl(output / 'packet/private_key.jsonl')}
        audit = []
        for item in read_jsonl(output / 'packet/blinded.jsonl'):
            key = private[item['item_id']]
            declared = declarations[key['task'], key['pair_id']]
            prompt_text = tokenizer.apply_chat_template(item['messages'], tokenize=False, add_generation_prompt=True)
            ids = list(tokenizer(prompt_text, add_special_tokens=False)['input_ids'])
            response = item['candidates'][0]['response']
            wire = json.dumps({name: response[name] for name in (
                'predicted_failure_mode', 'predicted_subtask', 'explanation', 'evidence', 'status')},
                ensure_ascii=False, separators=(',', ':'), allow_nan=False)
            full = tokenizer.apply_chat_template(item['messages'] + [{'role': 'assistant', 'content': wire}],
                                                 tokenize=False, add_generation_prompt=False)
            full_ids = list(tokenizer(full, add_special_tokens=False)['input_ids'])
            if (len(ids) != declared['input_tokens'] or not ids or full_ids[:len(ids)] != ids
                    or len(full_ids) <= len(ids) or full_ids[-1] != tokenizer.eos_token_id
                    or len(full_ids) > context_tokens or len(ids) + reserved_output_tokens > context_tokens):
                raise ValueError('pilot exact tokens/prefix/EOS/context differ from audited source; no truncation allowed')
            audit.append({'item_id': item['item_id'], 'split': key['split'], 'task': key['task'],
                'prompt_tokens': len(ids), 'actual_completion_tokens_with_eos': len(full_ids) - len(ids),
                'actual_total_tokens': len(full_ids), 'prompt_plus_reserved_output_tokens': len(ids) + reserved_output_tokens,
                'exact_prompt_prefix': True, 'rendered_eos': True})
        _write(output / 'token-audit.json', {'tokenizer_lock': lock, 'items': audit,
            'truncation': False, 'reviewed_sequences_audited': False,
            'scope': 'Actual source responses only; all human corrections require a fresh complete-pair audit.'})
        render_review_ui(packet_dir=output / 'packet', output_dir=output / 'workbooks', instructions=guidance)
        check_sources(receipt['inputs'])
        receipt.update(status=('ready_for_preference_annotation' if guidance is not None
                               else 'draft_pending_diagnostic_feedback_and_capacity'), counts=pilot['counts'],
            maximum_prompt_plus_reserve=max(r['prompt_plus_reserved_output_tokens'] for r in audit),
            artifacts={p.relative_to(output).as_posix(): fingerprint(p) for p in sorted(output.rglob('*'))
                       if p.is_file() and p != receipt_path})
        _write(receipt_path, receipt)
        return receipt
    except BaseException as exc:
        receipt.update(status='failed', error={'type': type(exc).__name__, 'message': str(exc)})
        _write(receipt_path, receipt)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cohort', 'source-index', 'manifest', 'bt-dir', 'tokenizer-dir', 'output-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--train-per-task', type=int, default=4)
    parser.add_argument('--dev-per-task', type=int, default=2)
    parser.add_argument('--context-tokens', type=int, default=57344)
    parser.add_argument('--reserved-output-tokens', type=int, default=2048)
    parser.add_argument('--review-guidance', type=Path,
                        help='explicit diagnostic-informed instructions; releases annotation only, never training')
    report = prepare_pilot(**vars(parser.parse_args()))
    print(json.dumps({k: report[k] for k in ('status', 'counts', 'human_decisions', 'training_eligible')}))


if __name__ == '__main__':
    main()
