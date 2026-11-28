"""Returned-run verification with explicit CPU fixtures, never real GPU evidence."""
from __future__ import annotations

import copy
import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile

import pytest

from scripts import compare_dpo_pilot as comparison
from scripts import verify_dpo_pilot as verify
from telemetry_reasoning.eval.review import fingerprint
from telemetry_reasoning.models import training_qualification as qualification
from telemetry_reasoning.models.training import load_training_config

from test_adapters import adapter, hashed, rebind  # noqa: F401
from test_dpo_pilot_comparison import case as comparison_case
from test_dpo_pilot_runner import kernel
from test_prepare_dpo_run import staged, finalize  # noqa: F401
from test_review_candidates import candidate_sources, training_case  # noqa: F401


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def read(path):
    return json.loads(path.read_text())


def freeze_source(job):
    for name in ('src', 'scripts', 'configs'):
        shutil.copytree(verify.ROOT / name, job / 'source' / name,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))


@pytest.fixture
def receipts(tmp_path, adapter):
    job, results = tmp_path / 'job', tmp_path / 'returned/results'
    freeze_source(job)
    data = job / 'inputs/reviewed-data'
    data.mkdir(parents=True)
    for split in ('train', 'dev'):
        (data / 'dpo').mkdir(exist_ok=True)
        (data / 'dpo' / (split + '.jsonl')).write_text('{"fixture":"not actual project annotations"}\n')
    (data / 'training_manifest.json').write_bytes((adapter['root'] / 'training_data_manifest.json').read_bytes())
    config_path = job / verify.TRAIN_CONFIG
    config = load_training_config(config_path)
    config_bytes = config_path.read_bytes()
    qdir = results / 'qualification'
    qdir.mkdir(parents=True)
    (qdir / 'training_config.yaml').write_bytes(config_bytes)
    (qdir / 'training_data_manifest.json').write_bytes((data / 'training_manifest.json').read_bytes())
    # This deliberately is not a valid pickle. Successful verification proves
    # the artifact is hashed rather than deserialized on the receiving machine.
    (qdir / 'optimizer_state.pt').write_bytes(b'explicit non-pickle optimizer fixture')
    runtime = dict(device='cuda', dtype='bfloat16', quantization=config.quantization,
        cuda_build='13.0', cuda_name='unit fixture only', cuda_capability=[12, 0],
        cuda_total_bytes=32 * 1024**3, package_versions=qualification.QLORA_PINS,
        sdk_implementation_sha256={}, attention_policy='sdpa_fused_only_no_math_fallback_v1',
        allocator={'backend': 'native', 'environment': verify.ALLOCATOR_ENV})
    sources = verify._model_sources(job)
    implementation = {'/home/unit/hpc/job/source/src/telemetry_reasoning/models/' + name: value
                      for name, value in sources.items()}
    q = dict(status='completed', synthetic=False, qualified_for_project_training=True,
        training_acceptance='reviewed_annotations_supplied', optimizer_acceptance='measured_reviewed_cuda_probe',
        profile_id=config.profile, qualification_scope='reviewed_export_cuda_optimizer_probe',
        model_variant='main', runtime=runtime, configuration=config.model_dump(mode='json'),
        implementation_sha256=implementation, config_sha256=fingerprint(config_path)['sha256'],
        input_sha256=verify._hashes(data), rows={'train': 1, 'dev': 1},
        artifacts={p.name: hashed(p) for p in qdir.iterdir()}, measurements=dict(
            adapter_save_reload_inference_matched=True, frozen_base_unchanged=True,
            optimizer_steps=1, changed_trainable_parameters=['explicit_fixture_only'],
            optimizer_state_reloaded=True, activation_checkpointing_enabled_for_backward=True,
            frozen_reference_checks=[{'fixture': True}], all_train_dev_rows_token_and_mask_audited=2,
            losses=[.5], gradient_norms=[1.], dev_metrics={'eval_loss': .5},
            effective_trainer_arguments={'completion_only_lm_head': True, 'ref_logps_precomputed': True,
                'quantization': config.quantization}, cuda_ooms=0,
            cuda_peak_allocated_bytes=1000, cuda_peak_reserved_bytes=2000))
    qpath = qdir / 'training_qualification.json'
    write(qpath, q)
    target = results / 'training'
    shutil.copytree(adapter['root'], target)
    adapter.update(root=target, path=target / 'adapter_spec.json')
    compatibility = adapter['expected']
    compatibility.update(base_model_id=config.model_id, base_revision=config.revision,
        tokenizer_id=config.model_id, tokenizer_revision=config.revision,
        quantization=config.quantization, dtype=config.dtype)
    adapter['spec'].update(compatibility, bitsandbytes_version=qualification.QLORA_PINS['bitsandbytes'])
    adapter['config'].update(base_model_name_or_path=config.model_id, revision=config.revision)
    adapter['receipt']['adapter_compatibility'] = copy.deepcopy(compatibility)
    for name, raw in (('training_config.yaml', config_bytes),
                      ('training_qualification.json', qpath.read_bytes())):
        (target / name).write_bytes(raw)
        adapter['spec']['files'][name] = hashed(target / name)
    training_names = {'training.py', 'training_data.py', 'prompts.py', 'llm.py', 'qlora_dpo.py',
        'adapters.py', 'training_qualification.py', 'prompt_serialization.py', 'constrained_bytes.py'}
    adapter['receipt'].update(input_sha256=verify._hashes(data), config_sha256=fingerprint(config_path)['sha256'],
        training_config=config.model_dump(mode='json'), runtime=runtime,
        implementation_sha256={name: sources[name] for name in training_names},
        qualification_sha256=fingerprint(qpath)['sha256'], optimizer_steps=2,
        metrics={'train_pairs_seen': 3, 'eval_loss': .5})
    rebind(adapter, receipt=True, config=True)
    return {'job': job, 'results': results, 'q': q, 'qpath': qpath, 'adapter': adapter,
            'output': tmp_path / 'verification', 'data': data}


def test_completed_receipts_verify_frozen_sources_runtime_artifacts_and_actual_counts_without_unpickling(receipts):
    report = verify._completed_receipts(receipts['job'], receipts['results'])
    assert report['qualification_verified'] is True
    assert report['training_verified'] is True
    assert report['optimizer_steps'] == 2
    assert report['train_preferences'] == report['dev_preferences'] == 1
    assert (receipts['results'] / 'qualification/optimizer_state.pt').read_bytes().startswith(b'explicit non-pickle')


@pytest.mark.parametrize('change', ['synthetic', 'optimizer_artifact', 'qualification_source', 'qualification_allocator',
                                  'train_steps', 'train_source', 'train_data', 'train_qualification_copy'])
def test_receipt_or_artifact_drift_cannot_pass(receipts, change):
    q, adapter = receipts['q'], receipts['adapter']
    if change == 'synthetic':
        q['synthetic'] = True
        write(receipts['qpath'], q)
    elif change == 'optimizer_artifact':
        (receipts['qpath'].parent / 'optimizer_state.pt').write_bytes(b'changed')
    elif change == 'qualification_source':
        q['implementation_sha256'][next(iter(q['implementation_sha256']))] = 'f' * 64
        write(receipts['qpath'], q)
    elif change == 'qualification_allocator':
        q['runtime']['allocator']['backend'] = 'cudaMallocAsync'
        write(receipts['qpath'], q)
    elif change == 'train_steps':
        adapter['receipt']['optimizer_steps'] = 1
        rebind(adapter, receipt=True)
    elif change == 'train_source':
        adapter['receipt']['implementation_sha256'].pop('training.py')
        rebind(adapter, receipt=True)
    elif change == 'train_data':
        (receipts['data'] / 'dpo/train.jsonl').write_text('{"changed":true}\n')
    else:
        (adapter['root'] / 'training_qualification.json').write_text('{}')
        rebind(adapter, receipt=True)
    with pytest.raises(ValueError):
        verify._completed_receipts(receipts['job'], receipts['results'])


def test_pipeline_complete_orchestration_checks_all_stages_and_local_comparison(receipts, monkeypatch):
    job, results = receipts['job'], receipts['results']
    monkeypatch.setattr(verify, '_verify_payload', lambda root: {'status': 'explicit_fixture_only', 'rows': {'train': 1, 'dev': 1}})
    executor = verify._script('execute_dpo_pilot.py', job / 'source')
    stages = []
    for stage in executor.build_plan(job, '/home/unit/r06/.venv-training/bin/python'):
        log = results / (stage['name'] + '.log')
        log.write_text('Explicit fixture, never actual CUDA execution.\n')
        stages.append({**stage, 'exit_code': 0, 'log': fingerprint(log)})
    write(results / 'kernel-report.json', kernel())
    saved_comparison = {'status': 'compared', 'comparison_valid': True}
    write(results / 'comparison/comparison.json', saved_comparison)
    write(results / 'pilot_run.json', {'schema_version': 1, 'kind': 'reviewed_dpo_pilot_execution',
        'status': 'completed', 'test_data_used': False, 'stages': stages,
        'project_training_executed': True, 'comparison_valid': True,
        'kernel_report': fingerprint(results / 'kernel-report.json'),
        'comparison': fingerprint(results / 'comparison/comparison.json')})
    write(results / 'runner_exit.json', {'script_exit_code': 0, 'input_hash_recheck_exit_code': 0, 'hard_limit_seconds': 7200})
    write(results / 'pilot_exit.json', {'pilot_exit_code': 0, 'log_exit_code': 0})
    write(results / 'environment.json', {'allocator': {'effective': verify.ALLOCATOR_ENV},
        'package_versions': qualification.QLORA_PINS, 'package_installation': 'not_attempted'})
    calls = []
    def recompute(job_arg, results_arg, output_arg):
        calls.append((job_arg, results_arg, output_arg))
        assert not (job_arg / 'results').exists()
        return saved_comparison
    monkeypatch.setattr(verify, '_recompute_comparison', recompute)
    result = verify.verify_return(job_root=job, results=results, output_dir=receipts['output'])
    assert result['status'] == 'verified_completed_run'
    assert result['project_training_executed'] is True and len(calls) == 1
    assert result['explanation_quality_improvement_established'] is False
    assert not (job / 'results').exists()
    log = results / (stages[0]['name'] + '.log')
    log.write_text('tampered stage log')
    with pytest.raises(ValueError, match='stage log'):
        verify.verify_return(job_root=job, results=results, output_dir=receipts['output'].with_name('bad-log'))


def test_real_portable_payload_partial_failure_is_diagnostic_not_training_success(staged, tmp_path):
    finalized = finalize(staged)
    job = Path(finalized['output_dir']) / Path(finalized['output_dir']).name
    results = tmp_path / 'returned/results'
    results.mkdir(parents=True)
    write(results / 'runner_exit.json', {'script_exit_code': 3, 'input_hash_recheck_exit_code': 0, 'hard_limit_seconds': 7200})
    report = verify.verify_return(job_root=job, results=results, output_dir=tmp_path / 'verified-failure')
    assert report['status'] == 'verified_failed_run'
    assert report['project_training_executed'] is False and report['comparison_valid'] is False
    assert report['portable_payload']['status'] == 'verified_portable_reviewed_payload'
    assert not (job / 'results').exists()


def test_runner_hash_recheck_and_success_without_pipeline_cannot_pass(receipts, monkeypatch):
    monkeypatch.setattr(verify, '_verify_payload', lambda root: {})
    results = receipts['results']
    write(results / 'runner_exit.json', {'script_exit_code': 0, 'input_hash_recheck_exit_code': 1, 'hard_limit_seconds': 7200})
    with pytest.raises(ValueError, match='hash recheck'):
        verify.verify_return(job_root=receipts['job'], results=results, output_dir=receipts['output'])
    write(results / 'runner_exit.json', {'script_exit_code': 0, 'input_hash_recheck_exit_code': 0, 'hard_limit_seconds': 7200})
    with pytest.raises(ValueError, match='lacks pipeline'):
        verify.verify_return(job_root=receipts['job'], results=results, output_dir=receipts['output'])


def archive_for(tmp_path, results):
    path = tmp_path / 'returned.tar.gz'
    with tarfile.open(path, 'w:gz') as archive:
        archive.add(results, arcname='results')
    Path(str(path) + '.sha256').write_text(hashlib.sha256(path.read_bytes()).hexdigest() + '  ' + path.name + '\n')
    return path


def test_return_archive_sidecar_safe_members_and_exact_extracted_bytes(tmp_path):
    results = tmp_path / 'returned/results'
    results.mkdir(parents=True)
    (results / 'log.txt').write_text('original bytes')
    archive = archive_for(tmp_path, results)
    assert verify.verify_archive(archive, results)['verified_files'] == 1
    (results / 'log.txt').write_text('modified bytes')
    with pytest.raises(ValueError, match='bytes|size'):
        verify.verify_archive(archive, results)
    (results / 'log.txt').write_text('original bytes')
    Path(str(archive) + '.sha256').write_text('f' * 64 + '  ' + archive.name + '\n')
    with pytest.raises(ValueError, match='sidecar'):
        verify.verify_archive(archive, results)


@pytest.mark.parametrize('member_name,kind', [('results/../escape', 'file'), ('/results/absolute', 'file'),
    ('results/link', 'symlink'), ('results/hard', 'hardlink'), ('results/log.txt', 'duplicate')])
def test_unsafe_return_archive_refused_without_extraction(tmp_path, member_name, kind):
    results = tmp_path / 'results'
    results.mkdir()
    (results / 'log.txt').write_bytes(b'fixture')
    path = tmp_path / 'bad.tar.gz'
    with tarfile.open(path, 'w:gz') as archive:
        first = tarfile.TarInfo('results/log.txt')
        first.size = 7
        archive.addfile(first, io.BytesIO(b'fixture'))
        member = tarfile.TarInfo(member_name)
        if kind in ('symlink', 'hardlink'):
            member.type = tarfile.SYMTYPE if kind == 'symlink' else tarfile.LNKTYPE
            member.linkname = '/outside'
            archive.addfile(member)
        else:
            member.size = 7
            archive.addfile(member, io.BytesIO(b'fixture'))
    Path(str(path) + '.sha256').write_text(hashlib.sha256(path.read_bytes()).hexdigest() + '  ' + path.name + '\n')
    with pytest.raises(ValueError, match='unsafe|duplicate'):
        verify.verify_archive(path, results)
    assert not (tmp_path / 'escape').exists()


def test_cpu_recomparison_uses_frozen_source_and_handles_different_hpc_paths(comparison_case, tmp_path):
    case = comparison_case
    job, returned = tmp_path / 'frozen-job', tmp_path / 'returned/results'
    freeze_source(job)
    def remote_paths(value):
        if isinstance(value, dict):
            return {key: '/home/unit/HPC/' + str(item).lstrip('/') if key == 'path' and str(item).startswith('/') else remote_paths(item)
                    for key, item in value.items()}
        if isinstance(value, list):
            return [remote_paths(item) for item in value]
        return value
    for arm in ('before', 'after', 'pretraining'):
        for manifest_path in case[arm].rglob('run_manifest.json'):
            # Real returns retain inaccessible absolute HPC source/input paths.
            write(manifest_path, remote_paths(read(manifest_path)))
    # Generate/save original authoritative comparison before relocation.
    report = comparison.compare_dpo_pilot(**{key: case[key] for key in ('before_dir', 'after_dir', 'bt_dir',
        'manifest', 'cohort', 'adapter_spec', 'output_dir', 'pretraining_dir')})
    for name, source in (('control', case['before']), ('after', case['after']), ('pretraining', case['pretraining']),
                         ('training', case['adapter']['root']), ('comparison', case['output_dir'])):
        shutil.copytree(source, returned / name)
    shutil.copytree(case['bt_dir'], job / 'inputs/evaluation')
    shutil.copyfile(case['manifest'], job / 'inputs/dataset_manifest.json')
    shutil.copyfile(case['cohort'], job / 'inputs/cohort.json')
    # Saved paths need not exist on this machine. Only raw identity/content and
    # semantic report equality matter; the frozen CPU code rebuilds all joins.
    saved = read(returned / 'comparison/comparison.json')
    write(returned / 'comparison/comparison.json', remote_paths(saved))
    verified = verify._recompute_comparison(job, returned, tmp_path / 'local-recomparison')
    assert verified['summary'] == report['summary']
    saved = read(returned / 'comparison/comparison.json')
    saved['summary']['after']['diagnosis']['joint_accuracy'] = .125
    write(returned / 'comparison/comparison.json', saved)
    with pytest.raises(ValueError, match='recomputed'):
        verify._recompute_comparison(job, returned, tmp_path / 'tampered-recomparison')


def test_verifier_cli_help_uses_only_project_src():
    import os
    import subprocess
    import sys
    result = subprocess.run([sys.executable, str(verify.ROOT / 'scripts/verify_dpo_pilot.py'), '--help'],
        env={**os.environ, 'PYTHONPATH': str(verify.ROOT / 'src')}, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert '--return-archive' in result.stdout
