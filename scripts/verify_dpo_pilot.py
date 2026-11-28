#!/usr/bin/env python
"""Verify an Alienware DPO return on CPU against its immutable original job.

No CUDA runtime is initialized and no optimizer checkpoint is deserialized.
Completed receipts and comparisons are independently checked; intact partial
failures are retained as diagnostics and cannot establish training success.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tarfile

if __name__ == '__main__':
    sys.dont_write_bytecode = True

from telemetry_reasoning.eval.review import check_sources, fingerprint, loads, read_jsonl
from telemetry_reasoning.models.adapters import AdapterSpec, verify_adapter
from telemetry_reasoning.models.training import load_training_config
from telemetry_reasoning.models import training_qualification as qualification


ROOT = Path(__file__).resolve().parents[1]
TRAIN_CONFIG = 'source/configs/training-dpo-pilot-49k-v1.yaml'
ALLOCATOR_ENV = {'PYTORCH_ALLOC_CONF': 'expandable_segments:True',
                 'PYTORCH_CUDA_ALLOC_CONF': None, 'PYTORCH_NO_CUDA_MEMORY_CACHING': None}


def _json(path):
    fingerprint(path)
    value = loads(Path(path).read_bytes())
    if not isinstance(value, dict):
        raise ValueError('expected a JSON object: ' + str(path))
    return value


def _relative(name):
    path = PurePosixPath(name)
    if (not isinstance(name, str) or not name or path.is_absolute() or '..' in path.parts
            or '\\' in name or path.as_posix() != name or any(ord(c) < 32 for c in name)):
        raise ValueError('unsafe returned artifact path')
    return path


def _inventory(root):
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError('returned results must be a regular directory')
    found = {}
    for path in sorted(root.rglob('*')):
        if path.is_symlink() or (not path.is_file() and not path.is_dir()):
            raise ValueError('returned results contain a symlink or special file')
        if path.is_file():
            found[path.relative_to(root).as_posix()] = fingerprint(path)
    return found


def _script(name, root=ROOT):
    path = Path(root) / 'scripts' / name
    spec = importlib.util.spec_from_file_location('_dpo_verify_' + Path(name).stem, path)
    module = importlib.util.module_from_spec(spec)
    old_dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
        sys.dont_write_bytecode = old_dont_write
    return module


def _verify_payload(job):
    return _script('prepare_dpo_run.py').verify_payload(job, require_reviews=True)


def _same_file(recorded, local, what):
    current = fingerprint(local)
    if not isinstance(recorded, dict) or any(recorded.get(key) != current[key] for key in ('sha256', 'size_bytes')):
        raise ValueError(what + ' file hash/size mismatch')


def verify_archive(archive_path, results):
    """Check sidecar and every safe tar member byte for byte, without extraction."""
    archive_path, results = Path(archive_path), Path(results)
    actual = fingerprint(archive_path)
    sidecar = Path(str(archive_path) + '.sha256')
    fingerprint(sidecar)
    lines = sidecar.read_text().splitlines()
    if len(lines) != 1 or lines[0] != actual['sha256'] + '  ' + archive_path.name:
        raise ValueError('return archive SHA-256 sidecar mismatch')
    local = _inventory(results)
    seen, files = set(), set()
    with tarfile.open(archive_path, 'r:gz') as archive:
        for member in archive.getmembers():
            name = member.name.rstrip('/') if member.isdir() else member.name
            path = _relative(name)
            if path.parts[0] != 'results' or name in seen or not (member.isfile() or member.isdir()):
                raise ValueError('unsafe, duplicate or unexpected return archive member')
            seen.add(name)
            if member.isdir():
                continue
            if len(path.parts) < 2:
                raise ValueError('invalid return archive file root')
            relative = PurePosixPath(*path.parts[1:]).as_posix()
            source = local.get(relative)
            if source is None or source['size_bytes'] != member.size:
                raise ValueError('return archive/extracted file set or size mismatch')
            handle, digest = archive.extractfile(member), hashlib.sha256()
            for block in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(block)
            if digest.hexdigest() != source['sha256']:
                raise ValueError('return archive and extracted bytes differ: ' + relative)
            files.add(relative)
    if files != set(local):
        raise ValueError('return archive/extracted file set mismatch')
    return {'archive': actual, 'sidecar': fingerprint(sidecar), 'verified_files': len(files)}


def _hashes(root):
    return {name: source['sha256'] for name, source in _inventory(root).items()}


def _model_sources(job):
    return {path.name: fingerprint(path)['sha256'] for path in
            (job / 'source/src/telemetry_reasoning/models').glob('*.py')}


def _named_hashes(value):
    if not isinstance(value, dict) or len({PurePosixPath(name).name for name in value}) != len(value):
        raise ValueError('invalid or duplicate source module inventory')
    return {PurePosixPath(name).name: digest for name, digest in value.items()}


def _completed_receipts(job, results):
    """Use exact frozen source/data/config semantics without relocating results."""
    data, config_path = job / 'inputs/reviewed-data', job / TRAIN_CONFIG
    config = load_training_config(config_path)
    expected_inputs = _hashes(data)
    rows = {split: len(read_jsonl(data / 'dpo' / (split + '.jsonl'))) for split in ('train', 'dev')}
    if not 1 <= rows['train'] <= 8 or not 1 <= rows['dev'] <= 4:
        raise ValueError('reviewed data exceed the bounded pilot or lack train/dev preferences')
    qpath, tpath = results / 'qualification/training_qualification.json', results / 'training/training_run_manifest.json'
    q = _json(qpath) if qpath.exists() else None
    t = _json(tpath) if tpath.exists() else None
    trained = t is not None and t.get('status') == 'completed'
    qualified = q is not None and q.get('status') == 'completed'
    evidence = {'qualification_verified': False, 'training_verified': False,
                'train_preferences': rows['train'], 'dev_preferences': rows['dev']}
    if trained and not qualified:
        raise ValueError('completed training lacks completed original CUDA qualification')
    for receipt, label in ((q, 'qualification'), (t, 'training')):
        if receipt is None or receipt.get('status') != 'completed':
            continue
        if (receipt.get('input_sha256') != expected_inputs or receipt.get('rows') != rows
                or receipt.get('config_sha256') != fingerprint(config_path)['sha256']):
            raise ValueError(label + ' reviewed export/config/count binding differs')
        expected_source = _model_sources(job)
        recorded = _named_hashes(receipt.get('implementation_sha256'))
        if not recorded or any(expected_source.get(name) != value for name, value in recorded.items()):
            raise ValueError(label + ' source module bytes differ from frozen job')
        if label == 'qualification' and recorded != expected_source:
            raise ValueError('qualification source module inventory is incomplete')
        training_names = {'training.py', 'training_data.py', 'prompts.py', 'llm.py', 'qlora_dpo.py',
                          'adapters.py', 'training_qualification.py', 'prompt_serialization.py', 'constrained_bytes.py'}
        if label == 'training' and set(recorded) != training_names:
            raise ValueError('training source module inventory is incomplete')
    if qualified:
        # Existing CPU verification checks all optimizer/mask/reference/reload,
        # finite dev, NF4 memory and artifact hashes, without torch.load.
        if _named_hashes(qualification._implementation()) != _model_sources(job):
            raise ValueError('run this verifier with the frozen job source on PYTHONPATH')
        runtime = t['runtime'] if trained else q['runtime']
        qualification.verify_qualification(qpath, config_path=config_path, data_dir=data, variant='main', runtime=runtime)
        if (q['runtime'].get('allocator') != {'backend': 'native', 'environment': ALLOCATOR_ENV}
                or (results / 'qualification/training_config.yaml').read_bytes() != config_path.read_bytes()
                or (results / 'qualification/training_data_manifest.json').read_bytes() != (data / 'training_manifest.json').read_bytes()):
            raise ValueError('qualification allocator or retained config/data differs')
        evidence.update(qualification_verified=True, qualification=fingerprint(qpath))
    if trained:
        target = tpath.parent
        spec_path = target / 'adapter_spec.json'
        spec = AdapterSpec.model_validate(_json(spec_path))
        adapter = verify_adapter(spec_path, expected=spec.compatibility())
        expected_steps = math.ceil(round(config.epochs * rows['train']) / config.gradient_accumulation_steps)
        if (t.get('optimizer_steps') != expected_steps or t.get('metrics', {}).get('train_pairs_seen') != round(config.epochs * rows['train'])
                or t.get('training_config') != config.model_dump(mode='json')
                or (target / 'training_config.yaml').read_bytes() != config_path.read_bytes()
                or (target / 'training_data_manifest.json').read_bytes() != (data / 'training_manifest.json').read_bytes()
                or (target / 'training_qualification.json').read_bytes() != qpath.read_bytes()
                or t.get('qualification_sha256') != fingerprint(qpath)['sha256']
                or spec.quantization != config.quantization or spec.dtype != config.dtype
                or spec.base_model_id != config.model_id or spec.base_revision != config.revision):
            raise ValueError('completed training steps/config/data/qualification/adapter differ from the bounded pilot')
        evidence.update(training_verified=True, training=fingerprint(tpath), adapter_spec=fingerprint(spec_path),
                        optimizer_steps=expected_steps, adapter=adapter.provenance())
    return evidence


def _stages(job, results, pipeline):
    plan = _script('execute_dpo_pilot.py', job / 'source').build_plan(job)
    stages = pipeline.get('stages')
    if not isinstance(stages, list) or len(stages) > len(plan):
        raise ValueError('invalid pipeline stage list')
    for event, expected in zip(stages, plan):
        if (not isinstance(event, dict) or event.get('name') != expected['name']
                or event.get('timeout_seconds') != expected['timeout_seconds']
                or type(event.get('exit_code')) is not int or not isinstance(event.get('argv'), list)
                or len(event['argv']) != len(expected['argv'])):
            raise ValueError('stage ordering/timeout/identity differs from frozen plan')
        # HPC absolute roots and executable differ; arguments/relative targets cannot.
        old_root = None
        for arg in event['argv']:
            marker = '/source/scripts/'
            if isinstance(arg, str) and marker in arg:
                old_root = arg.split(marker, 1)[0]
                break
        if old_root is None:
            raise ValueError('stage lacks an explicit frozen source script')
        expected_args = [str(arg).replace(str(job), '<JOB>') for arg in expected['argv'][1:]]
        actual_args = [str(arg).replace(old_root, '<JOB>') for arg in event['argv'][1:]]
        if actual_args != expected_args:
            raise ValueError('stage arguments differ from frozen pilot plan')
        _same_file(event.get('log'), results / (event['name'] + '.log'), 'stage log')
    if any(event['exit_code'] not in stage['allowed_exit_codes'] for event, stage in zip(stages[:-1], plan)):
        raise ValueError('pipeline proceeded beyond a rejected stage')
    return stages, plan


def _portable(value):
    if isinstance(value, dict):
        return {key: _portable(item) for key, item in value.items() if key != 'path'}
    if isinstance(value, list):
        return [_portable(item) for item in value]
    return value


def _recompute_comparison(job, results, output):
    command = [sys.executable, str(job / 'source/scripts/compare_dpo_pilot.py'),
        '--before-dir', str(results / 'control'), '--after-dir', str(results / 'after'),
        '--pretraining-dir', str(results / 'pretraining'), '--bt-dir', str(job / 'inputs/evaluation'),
        '--manifest', str(job / 'inputs/dataset_manifest.json'), '--cohort', str(job / 'inputs/cohort.json'),
        '--adapter-spec', str(results / 'training/adapter_spec.json'), '--output-dir', str(output)]
    env = {**os.environ, 'PYTHONPATH': str(job / 'source/src'), 'PYTHONNOUSERSITE': '1',
           'PYTHONDONTWRITEBYTECODE': '1', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
    completed = subprocess.run(command, env=env, cwd=job / 'source', capture_output=True, text=True, timeout=120)
    if completed.returncode not in (0, 1) or not (output / 'comparison.json').is_file():
        raise ValueError('independent CPU comparison failed: ' + completed.stderr[-2000:])
    local = _json(output / 'comparison.json')
    saved = _json(results / 'comparison/comparison.json')
    if _portable(saved) != _portable(local):
        raise ValueError('saved GPU comparison does not equal independently recomputed paired results')
    for name in ('per_item.jsonl',):
        declared = saved.get('artifacts', {}).get(name)
        _same_file(declared, results / 'comparison' / name, 'saved comparison artifact')
        if (results / 'comparison' / name).read_bytes() != (output / name).read_bytes():
            raise ValueError('saved paired per-item results differ from independent recomputation')
    return local


def verify_return(*, job_root, results, output_dir, return_archive=None):
    job, results, output = Path(job_root).resolve(), Path(results).resolve(), Path(output_dir)
    if output.exists() or output.is_symlink():
        raise ValueError('verification output must be fresh')
    if output.resolve() == job or output.resolve().is_relative_to(job) or output.resolve().is_relative_to(results):
        raise ValueError('verification output must be separate from immutable job and returned results')
    payload = _verify_payload(job)
    sources = list(_inventory(results).values())
    archive = verify_archive(return_archive, results) if return_archive else None
    runner = _json(results / 'runner_exit.json')
    if (runner.get('input_hash_recheck_exit_code') != 0 or runner.get('hard_limit_seconds') != 7200
            or type(runner.get('script_exit_code')) is not int):
        raise ValueError('runner input hash recheck failed or exit/timeout contract differs')
    pipeline_path, exit_path = results / 'pilot_run.json', results / 'pilot_exit.json'
    pipeline = _json(pipeline_path) if pipeline_path.exists() else None
    exited = _json(exit_path) if exit_path.exists() else None
    if exited is not None and (type(exited.get('pilot_exit_code')) is not int or exited.get('log_exit_code') != 0
            or exited['pilot_exit_code'] != runner['script_exit_code']):
        raise ValueError('pipeline/tee/runner exit receipts disagree')
    completed = pipeline is not None and pipeline.get('status') in (
        'completed', 'completed_with_baseline_drift', 'completed_with_generation_errors')
    if pipeline is not None:
        if (pipeline.get('schema_version') != 1 or pipeline.get('kind') != 'reviewed_dpo_pilot_execution'
                or pipeline.get('test_data_used') is not False):
            raise ValueError('unknown pipeline receipt or test data admitted')
        stages, plan = _stages(job, results, pipeline)
        if completed and (len(stages) != len(plan) or any(event['exit_code'] not in stage['allowed_exit_codes']
                for event, stage in zip(stages, plan)) or exited is None):
            raise ValueError('completed pipeline lacks all accepted bounded stages')
        if not completed and pipeline.get('status') not in ('failed', 'running'):
            raise ValueError('unknown incomplete pipeline state')
    elif runner['script_exit_code'] == 0:
        raise ValueError('successful runner lacks pipeline execution receipt')
    evidence = _completed_receipts(job, results)
    comparison = None
    if completed:
        if not evidence['training_verified'] or pipeline.get('project_training_executed') is not True:
            raise ValueError('completed pipeline lacks verified genuine reviewed-data training')
        expected_exit = 0 if pipeline['status'] == 'completed' else 1
        if runner['script_exit_code'] != expected_exit:
            raise ValueError('completed pipeline and runner status disagree')
        _script('execute_dpo_pilot.py', job / 'source').validate_kernel(results / 'kernel-report.json')
        _same_file(pipeline.get('kernel_report'), results / 'kernel-report.json', 'kernel receipt')
        _same_file(pipeline.get('comparison'), results / 'comparison/comparison.json', 'pipeline comparison')
        env = _json(results / 'environment.json')
        if (env.get('allocator', {}).get('effective') != ALLOCATOR_ENV
                or env.get('package_versions') != qualification.QLORA_PINS
                or env.get('package_installation') != 'not_attempted'):
            raise ValueError('runner environment differs from reused pinned allocator/runtime')
        output.mkdir(parents=True)
        comparison = _recompute_comparison(job, results, output / 'comparison-local')
        mapping = {'compared': 'completed', 'baseline_drift': 'completed_with_baseline_drift',
                   'compared_with_generation_errors': 'completed_with_generation_errors'}
        if (mapping.get(comparison['status']) != pipeline['status']
                or pipeline.get('comparison_valid') is not comparison['comparison_valid']):
            raise ValueError('pipeline and independently verified comparison assessment differ')
        status = 'verified_' + pipeline['status'] + '_run'
    else:
        if runner['script_exit_code'] == 0:
            raise ValueError('incomplete pipeline cannot have successful runner exit')
        status = 'verified_failed_run'
    check_sources(sources)
    report = {'schema_version': 1, 'kind': 'independent_dpo_pilot_return_verification', 'status': status,
        'artifact_verification': 'passed', 'portable_payload': payload, 'runner_exit': runner,
        'pipeline_status': pipeline.get('status') if pipeline else 'not_started_or_no_receipt',
        'evidence': evidence, 'project_training_executed': evidence['training_verified'],
        'comparison_valid': comparison.get('comparison_valid') if comparison else False,
        'comparison_status': comparison.get('status') if comparison else 'not_verified',
        'explanation_quality_improvement_established': False, 'test_data_used': False,
        'return_archive': archive, 'returned_files': sources,
        'limitations': ['CPU receipt verification does not admit a new GPU training run.',
            'Optimizer checkpoints are hashed only; no pickle is loaded.',
            'Tiny fixed dev changes do not establish general or statistical improvement.']}
    output.mkdir(parents=True, exist_ok=True)
    (output / 'verification.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('job-root', 'results', 'output-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--return-archive', type=Path)
    try:
        report = verify_return(**vars(parser.parse_args(argv)))
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError, tarfile.TarError) as exc:
        print('verification error: ' + str(exc), file=sys.stderr)
        return 2
    print(json.dumps({key: report[key] for key in ('status', 'artifact_verification', 'project_training_executed', 'comparison_valid')}))
    return 0 if report['status'] == 'verified_completed_run' else 1


if __name__ == '__main__':
    raise SystemExit(main())
