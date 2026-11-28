#!/usr/bin/env python
"""Verify a returned capacity diagnostic; never admit project training."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


def fingerprint(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return {'sha256': h.hexdigest(), 'size_bytes': path.stat().st_size}


def verify_return(results: Path, shape_plan: Path, source_root: Path | None = None):
    source_root = Path(source_root) if source_root is not None else Path(__file__).resolve().parents[1]
    results = results.resolve()
    runner = json.loads((results / 'runner_exit.json').read_bytes())
    if runner.get('input_hash_recheck_exit_code') != 0:
        raise ValueError('GPU input hash recheck did not pass')
    plan = json.loads(shape_plan.read_bytes())
    expected_lengths = plan['probe_lengths']
    receipt = results / 'capacity/memory_ceiling_probe.json'
    summary = {'schema_version': 1, 'artifact_verification': 'passed',
               'runner': runner, 'qualified_for_project_training': False,
               'reviewed_data_training_executed': False, 'shape_plan': fingerprint(shape_plan)}
    if not receipt.is_file():
        if runner['script_exit_code'] == 0:
            raise ValueError('successful runner is missing its capacity receipt')
        return {**summary, 'artifact_verification': 'not_available_pilot_not_started',
                'pilot_status': 'not_started_or_no_receipt', 'completed_lengths': [],
                'interpretation': 'Bootstrap or launch failed; retain install and runner logs. No capacity established.'}
    report = json.loads(receipt.read_bytes())
    if (report.get('synthetic') is not True or report.get('qualified_for_project_training') is not False
            or report.get('training_acceptance') != 'synthetic_memory_probe_only'
            or report.get('shape_plan_sha256') != fingerprint(shape_plan)['sha256']
            or report.get('shape_plan') != plan or report.get('probe_lengths') != expected_lengths):
        raise ValueError('returned receipt does not bind the declared synthetic shape plan')
    if 'allocator_policy' in plan:
        policy = plan['allocator_policy']
        allocator = report.get('runtime', {}).get('allocator', {})
        before = report.get('allocator_before_runtime', {})
        launcher = json.loads((results / 'allocator-environment.json').read_bytes())
        if (not isinstance(policy, dict) or policy.get('schema_version') != 1 or policy.get('backend') != 'native'
                or policy.get('environment') != {'PYTORCH_ALLOC_CONF': 'expandable_segments:True',
                    'PYTORCH_CUDA_ALLOC_CONF': None, 'PYTORCH_NO_CUDA_MEMORY_CACHING': None}
                or before.get('environment') != policy['environment']
                or launcher.get('effective') != policy['environment']):
            raise ValueError('capacity launcher/pre-import allocator policy differs')
        # A failed runtime preflight may have no live allocator measurement.
        if allocator or report.get('probes') or report.get('status') == 'completed':
            if allocator != {'environment': policy['environment'], 'backend': policy['backend']}:
                raise ValueError('capacity measured allocator differs from retry policy')
    implementation = report.get('implementation_sha256', {})
    normalized = {}
    if not isinstance(implementation, dict):
        raise ValueError('capacity implementation inventory must be a mapping')
    for remote_name, value in implementation.items():
        name = Path(remote_name).name
        if name in normalized or not name.endswith('.py') or '\\' in remote_name:
            raise ValueError('capacity implementation contains duplicate or unsafe module names')
        normalized[name] = value
    local_models = source_root / 'src/telemetry_reasoning/models'
    expected_implementation = {path.name: fingerprint(path)['sha256'] for path in local_models.glob('*.py')}
    if not expected_implementation or normalized != expected_implementation:
        raise ValueError('capacity implementation differs from the frozen source modules')
    expected_config = source_root / 'configs/training-qualification-qlora-v1.yaml'
    if report.get('config_sha256') != fingerprint(expected_config)['sha256']:
        raise ValueError('capacity configuration differs from the frozen source configuration')
    inventory = report.get('artifacts', {})
    if not isinstance(inventory, dict):
        raise ValueError('capacity artifact inventory must be a mapping')
    checked = 0
    for name, expected in inventory.items():
        rel = Path(name)
        if rel.is_absolute() or '..' in rel.parts or '\\' in name:
            raise ValueError('unsafe capacity artifact path')
        path = receipt.parent / rel
        if path.is_symlink() or not path.is_file() or fingerprint(path) != expected:
            raise ValueError(f'capacity artifact missing or changed: {name}')
        checked += 1
    probes = report.get('probes', [])
    if report.get('status') not in ('running', 'failed', 'completed') or any(
            row.get('status') not in ('running', 'failed', 'passed') for row in probes):
        raise ValueError('unsupported capacity receipt or probe status')
    actual_lengths = [row['total_tokens'] for row in probes]
    if actual_lengths != expected_lengths[:len(actual_lengths)]:
        raise ValueError('capacity shapes skipped, repeated, or reordered')
    completed, claimed, unverified = [], [], []
    complete = report.get('status') == 'completed'
    if complete and not inventory:
        raise ValueError('completed capacity receipt lacks an artifact inventory')
    required = ('frozen_base_unchanged', 'optimizer_state_reloaded', 'adapter_save_reload_inference_matched',
                'parameter_update_verified', 'reloaded_frozen_base_matched',
                'activation_checkpointing_enabled_for_backward')
    required_stages = {'model_setup', 'reference_forward', 'policy_forward_backward', 'optimizer_step',
                       'frozen_reference_recheck', 'adapter_inference_before_save', 'save_and_optimizer_reload',
                       'release_before_reload', 'adapter_reload', 'adapter_inference_after_reload'}
    for row in probes:
        if row['status'] != 'passed':
            if row is not probes[-1]:
                raise ValueError('capacity pilot continued after an incomplete or failed shape')
            continue
        operations = row.get('operations', {})
        if operations.get('optimizer_steps') != 1 or any(operations.get(key) is not True for key in required):
            raise ValueError('passed shape lacks optimizer/reference/save/reload evidence')
        if (not operations.get('changed_trainable_parameters')
                or not math.isfinite(operations.get('loss', float('nan')))
                or not math.isfinite(operations.get('gradient_norm', float('nan')))
                or operations['gradient_norm'] <= 0):
            raise ValueError('passed shape lacks finite loss and a nonzero parameter update')
        device = report.get('runtime', {}).get('cuda_device')
        if type(device) is not int or device < 0:
            raise ValueError('passed shape lacks a selected CUDA device')
        for key in ('loaded_model_placement', 'reloaded_model_placement'):
            placement = operations.get(key, {})
            if (placement.get('validated') is not True or placement.get('expected_cuda_device') != device
                    or placement.get('parameter_tensors', 0) <= 0
                    or set(placement.get('parameter_devices', {})) != {f'cuda:{device}'}
                    or any(tag != f'cuda:{device}' for tag in placement.get('buffer_devices', {}))
                    or placement.get('offload_hook_modules')):
                raise ValueError('passed shape lacks verified actual single-GPU tensor placement')
        reference = operations.get('frozen_reference_check', {})
        before, after = reference.get('before', []), reference.get('after', [])
        if (len(before) != 2 or len(after) != 2 or reference.get('atol') != .02
                or any(not math.isfinite(value) for value in before + after)
                or any(abs(a - b) > .02 for a, b in zip(before, after))):
            raise ValueError('passed shape lacks an unchanged finite frozen reference')
        events = [event for event in report.get('events', []) if event.get('total_tokens') == row['total_tokens']]
        if {event['stage'] for event in events if event['status'] == 'passed'} != required_stages or any(
                event['status'] != 'passed' for event in events):
            raise ValueError('passed shape lacks a complete successful stage journal')
        claimed.append(row['total_tokens'])
        required_files = {f"shape-{row['total_tokens']}/{name}" for name in (
            'complete_token_sequences.json', 'ref_log_probs.json', 'optimizer.pt',
            'adapter/adapter_config.json', 'adapter/adapter_model.safetensors',
            'loaded_model_placement.json', 'reloaded_model_placement.json')}
        if required_files <= inventory.keys():
            completed.append(row['total_tokens'])
        elif complete:
            raise ValueError('passed capacity shape lacks its required hashed artifacts')
        else:
            unverified.append(row['total_tokens'])
    if complete and (runner['script_exit_code'] != 0 or completed != expected_lengths
                     or report.get('optimizer_acceptance') != 'synthetic_api_smoke_only'):
        raise ValueError('completed capacity receipt contradicts runner or shape coverage')
    if not complete and runner['script_exit_code'] == 0:
        raise ValueError('runner claims success for incomplete capacity pilot')
    artifact_status = ('receipt_only_unverified_artifacts' if not inventory else
                       'partial_artifact_inventory' if unverified else 'passed')
    summary.update(pilot_status=report.get('status'), completed_lengths=completed,
                   claimed_completed_lengths=claimed, unverified_completed_lengths=unverified,
                   artifact_verification=artifact_status, source_verification='passed',
                   failed_or_active_stage=report.get('active_stage'), failure=report.get('failure'),
                   receipt=fingerprint(receipt), artifacts_checked=checked,
                   measurements=probes, runtime=report.get('runtime', {}),
                   interpretation='Synthetic shapes only; qualify exact reviewed sequences before project training.')
    if 'allocator_policy' in plan:
        for event in report.get('events', []):
            if event.get('status') != 'failed':
                continue
            diagnostic = event.get('failure_diagnostics')
            if not isinstance(diagnostic, dict) or not isinstance(diagnostic.get('files'), list) or not isinstance(diagnostic.get('errors'), dict):
                raise ValueError('failed retry stage lacks allocator diagnostics or explicit diagnostic errors')
            allowed = {'failure-memory-stats.json', 'failure-memory-summary.txt', 'failure-memory-snapshot.json'}
            if set(diagnostic['files']) - allowed:
                raise ValueError('unexpected failure diagnostic filename')
            if 'cuda' not in diagnostic['errors'] and allowed - (set(diagnostic['files']) | set(diagnostic['errors'])):
                raise ValueError('missing failure diagnostic without an explicit collection error')
            prefix = f"shape-{event['total_tokens']}/" if 'total_tokens' in event else ''
            if any(prefix + name not in inventory for name in diagnostic['files']):
                raise ValueError('failure diagnostic lacks a hashed artifact')
        summary['allocator_environment_verified'] = True
        summary['allocator_policy_verified'] = bool(allocator)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--shape-plan', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, default=Path(__file__).resolve().parents[1],
                        help='matching frozen source tree; defaults to the tree containing this script')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('verification output must be absent')
    report = verify_return(args.results, args.shape_plan, args.source_root)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ('artifact_verification', 'pilot_status', 'completed_lengths', 'qualified_for_project_training')}))


if __name__ == '__main__':
    main()
