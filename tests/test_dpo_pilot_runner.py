"""Bounded real-run wiring and shell failure preservation; no GPU assertions."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
SPEC = importlib.util.spec_from_file_location('execute_pilot', ROOT / 'scripts/execute_dpo_pilot.py')
PILOT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PILOT)


def test_real_plan_orders_literal_baseline_qualification_training_and_matched_conditions(tmp_path):
    stages = PILOT.build_plan(tmp_path, '/fixture/python')
    names = [s['name'] for s in stages]
    assert names == ['kernel', 'pretraining-pick_up_object', 'pretraining-transport_object',
                     'qualification', 'training', 'control-pick_up_object', 'control-transport_object',
                     'after-pick_up_object', 'after-transport_object', 'comparison']
    assert all(0 < s['timeout_seconds'] <= 3600 for s in stages)
    for stage in stages[1:3]:
        assert '--adapter-spec' not in stage['argv']
    for stage in stages[5:7]:
        assert stage['argv'][stage['argv'].index('--adapter-condition') + 1] == 'disabled'
    for stage in stages[7:9]:
        assert stage['argv'][stage['argv'].index('--adapter-condition') + 1] == 'enabled'
    qual, train = stages[3:5]
    for flag in ('--data-dir', '--config', '--tokenizer-dir'):
        assert qual['argv'][qual['argv'].index(flag) + 1] == train['argv'][train['argv'].index(flag) + 1]
    assert str(tmp_path / 'results/qualification/training_qualification.json') in train['argv']
    assert not any('--check-original-inputs' in s['argv'] or '--probe-lengths' in s['argv'] for s in stages)


def kernel():
    return dict(status='passed', probe_kind='llama31_bfloat16_sdpa_kernel_v1', chunk_tokens=2048,
                prefix_tokens=49152, math_backend_enabled=False,
                cases=[dict(name=n, status='passed', finite_output=True,
                            sdpa_operators=['aten::_scaled_dot_product_flash_attention'])
                       for n in ('first_prefill_gqa','prefix_prefill_bool','prefix_prefill_bfloat16','single_token_decode_gqa')])


@pytest.mark.parametrize('problem', ['prefix', 'math', 'missing_case', 'failed_case', 'nonfinite', 'math_operator'])
def test_kernel_refusal_cannot_proceed_to_model_operations(tmp_path, problem):
    value = kernel()
    if problem == 'prefix': value['prefix_tokens'] = 65536
    if problem == 'math': value['math_backend_enabled'] = True
    if problem == 'missing_case': value['cases'].pop()
    if problem == 'failed_case': value['cases'][0]['status'] = 'failed'
    if problem == 'nonfinite': value['cases'][0]['finite_output'] = False
    if problem == 'math_operator': value['cases'][0]['sdpa_operators'] = ['aten::_scaled_dot_product_attention_math']
    path = tmp_path / 'kernel.json'
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='kernel report'):
        PILOT.validate_kernel(path)


def test_pending_reviews_refuse_before_any_results_or_process(tmp_path, monkeypatch):
    monkeypatch.setattr(PILOT, '__file__', str(tmp_path / 'source/scripts/execute_dpo_pilot.py'))
    def refuse(*args, **kwargs):
        raise ValueError('awaiting actual reviews')
    monkeypatch.setitem(sys.modules, 'prepare_dpo_run', SimpleNamespace(verify_payload=refuse))
    monkeypatch.setattr(PILOT.subprocess, 'run', lambda *a, **k: pytest.fail('process reached pending reviews'))
    with pytest.raises(ValueError, match='awaiting actual reviews'):
        PILOT.execute(tmp_path)
    assert not (tmp_path / 'results').exists()


def test_failed_stage_retains_exit_code_log_and_timeout_guard(tmp_path, monkeypatch):
    def run(argv, **kwargs):
        assert argv[:4] == ['timeout', '--signal=TERM', '--kill-after=30s', '12s']
        kwargs['stdout'].write(b'explicit fixture refusal\n')
        return SimpleNamespace(returncode=124)
    monkeypatch.setattr(PILOT.subprocess, 'run', run)
    result = PILOT.run_stage(dict(name='fixture', timeout_seconds=12, argv=['fixture-python']),
                             cwd=tmp_path, log_path=tmp_path / 'failure.log')
    assert result['exit_code'] == 124 and result['timeout_seconds'] == 12
    assert (tmp_path / 'failure.log').read_text() == 'explicit fixture refusal\n'
    assert result['log']['size_bytes'] > 0


def test_validate_inference_loaded_fails_fast_when_weights_did_not_load(tmp_path):
    arm = tmp_path / 'pretraining/pick_up_object'
    arm.mkdir(parents=True)
    (arm / 'run_manifest.json').write_text(json.dumps({
        'backend_provenance': {'weights_loaded': False, 'tokenizer_loaded': True},
    }))
    with pytest.raises(RuntimeError, match='failed to load HF model weights/tokenizer'):
        PILOT.validate_inference_loaded(arm, 'pretraining-pick_up_object')
    (arm / 'run_manifest.json').write_text(json.dumps({
        'backend_provenance': {
            'weights_loaded': True, 'tokenizer_loaded': True,
            'device_placement': {'validated': True},
        },
    }))
    PILOT.validate_inference_loaded(arm, 'pretraining-pick_up_object')


@pytest.mark.parametrize('status,valid,expected', [('completed',True,0),
    ('completed_with_baseline_drift',False,1), ('completed_with_generation_errors',True,1)])
def test_cli_does_not_report_clean_completion_for_a_problematic_comparison(tmp_path, monkeypatch, status, valid, expected):
    monkeypatch.setattr(sys, 'argv', ['execute_dpo_pilot.py', '--job-root', str(tmp_path), '--run'])
    monkeypatch.setattr(PILOT, 'execute', lambda root: dict(status=status, project_training_executed=True,
                                                          comparison_valid=valid))
    assert PILOT.main() == expected


def test_frozen_cli_entrypoints_preserve_source_without_bytecode_environment_override(tmp_path):
    frozen = tmp_path / 'source'
    for name in ('src', 'scripts', 'configs'):
        shutil.copytree(ROOT / name, frozen / name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    env = {**os.environ, 'PYTHONPATH': str(frozen / 'src'), 'PYTHONNOUSERSITE': '1'}
    env.pop('PYTHONDONTWRITEBYTECODE', None)
    env.pop('PYTHONPYCACHEPREFIX', None)
    for script in ('execute_dpo_pilot.py','prepare_dpo_run.py','compare_dpo_pilot.py',
                   'verify_dpo_pilot.py','export_dpo_comparison_review.py'):
        result = subprocess.run([sys.executable, str(frozen / 'scripts' / script), '--help'],
                                env=env, cwd=frozen, capture_output=True, text=True, timeout=20)
        assert result.returncode == 0, result.stderr
        assert not list(frozen.rglob('__pycache__'))
        assert not list(frozen.rglob('*.pyc'))


@pytest.mark.parametrize('failure,expected', [('',0),('pipeline',2),('timeout',124),('pip',3)])
def test_shell_reuses_env_packages_failure_and_preserves_existing_results(tmp_path, failure, expected):
    for command in ('bash','tar','sha256sum'):
        if not shutil.which(command): pytest.skip(command + ' required')
    home = tmp_path / 'home'
    job = tmp_path / 'dpo-pilot-20261123-r09'
    (job / 'source').mkdir(parents=True)
    (job / 'transfer_manifest.json').write_text('{}')
    (job / 'SHA256SUMS').write_text(hashlib.sha256(b'{}').hexdigest() + '  transfer_manifest.json\n')
    py = home / 'CMSC723/training-capacity-20261121-r06/.venv-training/bin/python'
    py.parent.mkdir(parents=True)
    calls = tmp_path / 'calls.jsonl'
    py.write_text('#!' + sys.executable + '\n' + '''
import json,os,pathlib,sys
args=sys.argv[1:]
with open(os.environ['FIXTURE_CALLS'],'a') as f:
 f.write(json.dumps({'argv':args,'allocator':{k:os.environ.get(k) for k in ['PYTORCH_ALLOC_CONF','PYTORCH_CUDA_ALLOC_CONF','PYTORCH_NO_CUDA_MEMORY_CACHING']}})+'\\n')
if args and args[0]=='-': sys.stdin.read();print('{}')
if args[:3]==['-m','pip','check'] and os.environ['FIXTURE_FAILURE']=='pip':sys.exit(3)
if args and args[0]=='scripts/execute_dpo_pilot.py':
 root=pathlib.Path(args[args.index('--job-root')+1])
 (root/'results/pilot_run.json').write_text(json.dumps({'status':'explicit_fixture_only_no_gpu'}))
 if os.environ['FIXTURE_FAILURE']=='pipeline':sys.exit(2)
 if os.environ['FIXTURE_FAILURE']=='timeout':sys.exit(124)
''')
    py.chmod(0o755)
    py_hash = hashlib.sha256(py.read_bytes()).hexdigest()
    commands = tmp_path / 'commands'
    commands.mkdir()
    for name, body in {'timeout': 'while [[ "$1" == --* ]]; do shift; done; shift; exec "$@"',
                       'nvidia-smi': 'echo fixture-snapshot; exit 1'}.items():
        target = commands / name
        target.write_text('#!/usr/bin/env bash\n' + body + '\n')
        target.chmod(0o755)
    env = dict(os.environ, HOME=str(home), PATH=str(commands)+os.pathsep+os.environ['PATH'],
               FIXTURE_CALLS=str(calls), FIXTURE_FAILURE=failure,
               PYTORCH_ALLOC_CONF='max_split_size_mb:64', PYTORCH_CUDA_ALLOC_CONF='backend:cudaMallocAsync',
               PYTORCH_NO_CUDA_MEMORY_CACHING='1')
    env.pop('BNB_CUDA_VERSION',None)
    command = ['bash', str(ROOT / 'scripts/run_dpo_pilot.sh'), '--reuse-training-env', str(py.parent.parent)]
    result = subprocess.run(command,cwd=job,env=env,capture_output=True,text=True,timeout=20)
    assert result.returncode == expected, result.stderr
    rows = [json.loads(line) for line in calls.read_text().splitlines()]
    assert all(r['allocator']=={'PYTORCH_ALLOC_CONF':'expandable_segments:True',
        'PYTORCH_CUDA_ALLOC_CONF':None,'PYTORCH_NO_CUDA_MEMORY_CACHING':None} for r in rows)
    assert not any('install' in r['argv'] or 'venv' in r['argv'] for r in rows)
    assert hashlib.sha256(py.read_bytes()).hexdigest()==py_hash
    archive = home / 'CMSC723/dpo-pilot-results-20261123-r09.tar.gz'
    with tarfile.open(archive) as tar:
        receipt=json.load(tar.extractfile('results/runner_exit.json'))
        assert receipt['script_exit_code']==expected and receipt['input_hash_recheck_exit_code']==0
        assert not any('.venv' in n for n in tar.getnames())
        if failure != 'pip':
            assert json.load(tar.extractfile('results/pilot_exit.json'))['pilot_exit_code']==expected
    before=archive.read_bytes()
    again=subprocess.run(command,cwd=job,env=env,capture_output=True,timeout=20)
    assert again.returncode!=0 and archive.read_bytes()==before
