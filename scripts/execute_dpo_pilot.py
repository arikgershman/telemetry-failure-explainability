#!/usr/bin/env python
"""Execute a frozen reviewed-data DPO pilot; default only describes the plan.

Every model operation runs in a separate bounded subprocess. The adapter-free
pretraining arm is followed by reviewed-data qualification, fresh-base training,
and the matched final-adapter disabled/enabled comparison. No test input is used.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys
import time

if __name__ == '__main__':
    sys.dont_write_bytecode = True  # Frozen source inventories must stay immutable.

from telemetry_reasoning.eval.review import fingerprint, loads, read_jsonl
from telemetry_reasoning.models.training import check_training, load_training_config
from telemetry_reasoning.models.training_qualification import _write

TASKS = ('pick_up_object', 'transport_object')
TRAIN_CONFIG = 'source/configs/training-dpo-pilot-49k-v1.yaml'
INFERENCE_CONFIG = 'source/configs/llm-dpo-pilot-49k-v1.yaml'


def build_plan(job_root, python=sys.executable):
    root = Path(job_root).resolve()
    results, scripts = root / 'results', root / 'source/scripts'
    common = ['--data-dir', str(root / 'inputs/reviewed-data'), '--variant', 'main',
              '--config', str(root / TRAIN_CONFIG), '--tokenizer-dir', str(root / 'inputs/tokenizer')]
    plan = [{'name': 'kernel', 'timeout_seconds': 180, 'allowed_exit_codes': [0],
             'argv': [str(python), str(scripts / 'probe_cuda_inference.py'), '--chunk-tokens', '2048',
                      '--prefix-tokens', '49152', '--output', str(results / 'kernel-report.json')]}]

    def inference(arm, condition=None):
        for task in TASKS:
            argv = [str(python), str(scripts / 'run_llm.py'), '--bt-dir',
                    str(root / 'inputs/evaluation' / task / 'bt'), '--config', str(root / INFERENCE_CONFIG),
                    '--variants', 'main', '--backend', 'hf', '--output-dir', str(results / arm / task)]
            if condition:
                argv += ['--adapter-spec', str(results / 'training/adapter_spec.json'),
                         '--adapter-condition', condition]
            plan.append({'name': arm + '-' + task, 'timeout_seconds': 900,
                         'allowed_exit_codes': [0, 1], 'argv': argv})

    inference('pretraining')
    plan.append({'name': 'qualification', 'timeout_seconds': 1800, 'allowed_exit_codes': [0],
                 'argv': [str(python), str(scripts / 'qualify_training.py'), *common,
                          '--output-dir', str(results / 'qualification'), '--run']})
    plan.append({'name': 'training', 'timeout_seconds': 3600, 'allowed_exit_codes': [0],
                 'argv': [str(python), str(scripts / 'train_adapter.py'), *common,
                          '--llm-config', str(root / INFERENCE_CONFIG),
                          '--qualification', str(results / 'qualification/training_qualification.json'),
                          '--adapter-id', 'main-' + root.name,
                          '--output-dir', str(results / 'training'), '--run']})
    inference('control', 'disabled')
    inference('after', 'enabled')
    plan.append({'name': 'comparison', 'timeout_seconds': 120, 'allowed_exit_codes': [0, 1],
                 'argv': [str(python), str(scripts / 'compare_dpo_pilot.py'),
                          '--before-dir', str(results / 'control'), '--after-dir', str(results / 'after'),
                          '--pretraining-dir', str(results / 'pretraining'),
                          '--bt-dir', str(root / 'inputs/evaluation'),
                          '--manifest', str(root / 'inputs/dataset_manifest.json'),
                          '--cohort', str(root / 'inputs/cohort.json'),
                          '--adapter-spec', str(results / 'training/adapter_spec.json'),
                          '--output-dir', str(results / 'comparison')]})
    return plan


def validate_kernel(path):
    report = loads(Path(path).read_bytes())
    names = {'first_prefill_gqa', 'prefix_prefill_bool', 'prefix_prefill_bfloat16', 'single_token_decode_gqa'}
    rows = report.get('cases', [])
    if (report.get('status') != 'passed' or report.get('probe_kind') != 'llama31_bfloat16_sdpa_kernel_v1'
            or report.get('chunk_tokens') != 2048 or report.get('prefix_tokens') != 49152
            or report.get('math_backend_enabled') is not False or len(rows) != 4
            or {r.get('name') for r in rows} != names
            or any(r.get('status') != 'passed' or r.get('finite_output') is not True
                   or not r.get('sdpa_operators') or any('math' in op for op in r['sdpa_operators']) for r in rows)):
        raise ValueError('fresh 49k fused-only CUDA kernel report did not pass all four shapes')
    return fingerprint(path)


def validate_training(root):
    from telemetry_reasoning.models.adapters import AdapterSpec, verify_adapter
    root = Path(root)
    target = root / 'results/training'
    spec = AdapterSpec.model_validate(loads((target / 'adapter_spec.json').read_bytes()))
    verify_adapter(target / 'adapter_spec.json', expected=spec.compatibility())
    report = loads((target / 'training_run_manifest.json').read_bytes())
    config = load_training_config(root / TRAIN_CONFIG)
    n_train = len(read_jsonl(root / 'inputs/reviewed-data/dpo/train.jsonl'))
    n_dev = len(read_jsonl(root / 'inputs/reviewed-data/dpo/dev.jsonl'))
    expected_steps = math.ceil(round(config.epochs * n_train) / config.gradient_accumulation_steps)
    if (not 1 <= n_train <= 8 or not 1 <= n_dev <= 4 or report.get('optimizer_steps') != expected_steps
            or report.get('metrics', {}).get('train_pairs_seen') != round(config.epochs * n_train)
            or (target / 'training_config.yaml').read_bytes() != (root / TRAIN_CONFIG).read_bytes()
            or (target / 'training_data_manifest.json').read_bytes()
               != (root / 'inputs/reviewed-data/training_manifest.json').read_bytes()):
        raise ValueError('actual training configuration, selected counts or optimizer steps differ from bounded pilot')
    return {'train_pairs': n_train, 'dev_preferences': n_dev, 'optimizer_steps': expected_steps,
            'train_pairs_seen': report['metrics']['train_pairs_seen'],
            'dev_metrics_after': {k: v for k, v in report['metrics'].items() if k.startswith('eval_')},
            'adapter_spec': fingerprint(target / 'adapter_spec.json')}


def validate_inference_loaded(output_dir: Path, stage_name: str) -> None:
    """Fail fast if HF weights/tokenizer never loaded instead of continuing into later stages."""
    manifest_path = Path(output_dir) / 'run_manifest.json'
    if not manifest_path.is_file():
        raise RuntimeError(f'{stage_name} produced no run_manifest.json; see its log')
    manifest = loads(manifest_path.read_bytes())
    runtime = manifest.get('backend_provenance') or {}
    if runtime.get('weights_loaded') is not True or runtime.get('tokenizer_loaded') is not True:
        raise RuntimeError(
            f'{stage_name} failed to load HF model weights/tokenizer '
            f'(weights_loaded={runtime.get("weights_loaded")}, tokenizer_loaded={runtime.get("tokenizer_loaded")}); see its log'
        )
    placement = runtime.get('device_placement')
    if placement is not None and placement.get('validated') is not True:
        raise RuntimeError(f'{stage_name} did not pass CUDA device placement validation; see its log')


def run_stage(stage, *, cwd, log_path):
    """GNU timeout terminates the child process group, including descendants."""
    started = time.monotonic()
    with Path(log_path).open('xb') as log:
        result = subprocess.run(['timeout', '--signal=TERM', '--kill-after=30s',
            str(stage['timeout_seconds']) + 's', *stage['argv']], cwd=cwd,
            stdout=log, stderr=subprocess.STDOUT, check=False)
    return {'name': stage['name'], 'argv': stage['argv'], 'exit_code': result.returncode,
            'elapsed_seconds': time.monotonic() - started, 'timeout_seconds': stage['timeout_seconds'],
            'log': fingerprint(log_path)}


def execute(job_root):
    from prepare_dpo_run import verify_payload
    root = Path(job_root).resolve()
    if Path(__file__).resolve() != root / 'source/scripts/execute_dpo_pilot.py':
        raise ValueError('execute the exact frozen source in the transferred job')
    verify_payload(root, require_reviews=True)
    results = root / 'results'
    results.mkdir(exist_ok=True)
    receipt_path = results / 'pilot_run.json'
    if receipt_path.exists() or receipt_path.is_symlink():
        raise ValueError('pilot output already exists; resume is not supported')
    # Portable provenance and every corrected sequence are rechecked before any
    # CUDA subprocess. The exact original Mac input paths are deliberately not used.
    check_training(root / 'inputs/reviewed-data', root / TRAIN_CONFIG, 'main', results / 'training',
                   tokenizer_dir=root / 'inputs/tokenizer')
    report = {'schema_version': 1, 'kind': 'reviewed_dpo_pilot_execution', 'status': 'running',
              'started_utc': datetime.now(timezone.utc).isoformat(), 'stages': [],
              'project_training_executed': False, 'adapter_quality': 'not_evaluated',
              'test_data_used': False, 'comparison_valid': False}
    _write(receipt_path, report)
    try:
        for stage in build_plan(root):
            report['active_stage'] = stage['name']
            _write(receipt_path, report)
            print('Running ' + stage['name'], flush=True)
            event = run_stage(stage, cwd=root / 'source', log_path=results / (stage['name'] + '.log'))
            report['stages'].append(event)
            _write(receipt_path, report)
            if event['exit_code'] not in stage['allowed_exit_codes']:
                raise RuntimeError(f"{stage['name']} failed with exit {event['exit_code']}; see its log")
            if stage['name'] == 'kernel':
                report['kernel_report'] = validate_kernel(results / 'kernel-report.json')
            elif stage['name'] == 'training':
                report['training'] = validate_training(root)
                report['project_training_executed'] = True
            elif stage['name'].startswith(('pretraining-', 'control-', 'after-')):
                arm, task = stage['name'].split('-', 1)
                validate_inference_loaded(results / arm / task, stage['name'])
        comparison = loads((results / 'comparison/comparison.json').read_bytes())
        report['comparison_valid'] = comparison.get('comparison_valid') is True
        comparison_status = comparison.get('status')
        if comparison_status not in ('compared', 'baseline_drift', 'compared_with_generation_errors'):
            raise ValueError('comparison returned an unknown assessment status')
        report['comparison_status'] = comparison_status
        report['status'] = {'compared': 'completed', 'baseline_drift': 'completed_with_baseline_drift',
                           'compared_with_generation_errors': 'completed_with_generation_errors'}[comparison_status]
        report['comparison'] = fingerprint(results / 'comparison/comparison.json')
        report['explanation_quality'] = 'requires_blinded_human_comparison_after_return'
        report['adapter_quality'] = 'pilot_metrics_only_no_general_improvement_claim'
        verify_payload(root, require_reviews=True)
    except Exception as exc:
        report.update(status='failed', failure={'type': type(exc).__name__, 'message': str(exc)})
        raise
    finally:
        report['completed_utc'] = datetime.now(timezone.utc).isoformat()
        _write(receipt_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job-root', type=Path, required=True)
    parser.add_argument('--run', action='store_true', help='execute actual reviewed-data CUDA experiment')
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'gpu_execution': 'not_launched', 'stages': build_plan(args.job_root)}, indent=2))
        return 0
    try:
        report = execute(args.job_root)
    except (OSError, ValueError, RuntimeError, KeyError, ImportError) as exc:
        print('DPO pilot error: ' + str(exc), file=sys.stderr)
        return 2
    print(json.dumps({k: report[k] for k in ('status', 'project_training_executed', 'comparison_valid')}))
    return 0 if report['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
