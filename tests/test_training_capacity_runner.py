"""Exercise the user-run shell's success/failure packaging without CUDA or pip."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('failure', ['', 'install', 'pilot'])
@pytest.mark.parametrize('reuse', [False, True])
def test_capacity_runner_isolated_env_stop_and_return(tmp_path, failure, reuse):
    effective_failure = '' if reuse and failure == 'install' else failure
    home = tmp_path / 'home'
    cmsc = home / 'CMSC723'
    name = 'training-capacity-20261122-r07' if reuse else 'training-capacity-20261121-r06'
    job = cmsc / name
    job.mkdir(parents=True)
    (job / 'source').mkdir()
    base = cmsc / 'telemetry-failure-explainability-alienware-20261118/.venv-gpu/bin/python'
    base.parent.mkdir(parents=True)
    stub = f'''#!{sys.executable}
import json, os, pathlib, shutil, sys
args = sys.argv[1:]
with open(os.environ['STUB_CALLS'], 'a') as log:
    log.write(json.dumps({{'executable': sys.argv[0], 'args': args,
        'allocator': {{key: os.environ.get(key) for key in ('PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_NO_CUDA_MEMORY_CACHING')}}}}) + '\\n')
if args[:2] == ['-m', 'venv']:
    target = pathlib.Path(args[2]) / 'bin/python'
    target.parent.mkdir(parents=True)
    shutil.copyfile(__file__, target)
    target.chmod(0o755)
elif args[:3] == ['-m', 'pip', 'install']:
    if os.environ.get('STUB_FAILURE') == 'install': sys.exit(3)
elif args and args[0].endswith('qualify_training.py'):
    target = pathlib.Path(args[args.index('--output-dir') + 1])
    target.mkdir()
    (target / 'memory_ceiling_probe.json').write_text(json.dumps({{'status': 'running', 'synthetic': True, 'qualified_for_project_training': False}}))
    if os.environ.get('STUB_FAILURE') == 'pilot': sys.exit(124)
'''
    base.write_text(stub)
    base.chmod(0o755)
    base_hash = hashlib.sha256(base.read_bytes()).hexdigest()
    script = job / 'run_training_capacity.sh'
    shutil.copyfile(ROOT / 'scripts/run_training_capacity.sh', script)
    (job / 'transfer_manifest.json').write_text('{}')
    (job / 'SHA256SUMS').write_text(f'{hashlib.sha256(script.read_bytes()).hexdigest()}  run_training_capacity.sh\n')
    tools = tmp_path / 'tools'
    tools.mkdir()
    timeout = tools / 'timeout'
    timeout.write_text('#!/bin/bash\nwhile [[ "$1" == --* ]]; do shift; done\nshift\nexec "$@"\n')
    timeout.chmod(0o755)
    smi = tools / 'nvidia-smi'
    smi.write_text('#!/bin/bash\necho stub-gpu\n')
    smi.chmod(0o755)
    calls = tmp_path / 'calls.jsonl'
    env = dict(os.environ, HOME=str(home), PATH=str(tools) + os.pathsep + os.environ['PATH'],
               STUB_FAILURE=failure, STUB_CALLS=str(calls), PYTORCH_ALLOC_CONF='max_split_size_mb:64',
               PYTORCH_CUDA_ALLOC_CONF='backend:cudaMallocAsync', PYTORCH_NO_CUDA_MEMORY_CACHING='1')
    env.pop('BNB_CUDA_VERSION', None)
    reused_python = cmsc / 'training-capacity-20261121-r06/.venv-training/bin/python'
    command = ['bash', str(script)]
    if reuse:
        reused_python.parent.mkdir(parents=True)
        shutil.copyfile(base, reused_python)
        reused_python.chmod(0o755)
        command += ['--reuse-training-env', str(reused_python.parent.parent)]
    result = subprocess.run(command, cwd=job, env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode == (0 if not effective_failure else 2 if effective_failure == 'pilot' else 3), result.stderr
    assert hashlib.sha256(base.read_bytes()).hexdigest() == base_hash
    rows = [json.loads(line) for line in calls.read_text().splitlines()]
    assert all(row['allocator'] == {'PYTORCH_ALLOC_CONF': 'expandable_segments:True',
        'PYTORCH_CUDA_ALLOC_CONF': None, 'PYTORCH_NO_CUDA_MEMORY_CACHING': None} for row in rows)
    installs = [r for r in rows if r['args'][:3] == ['-m', 'pip', 'install']]
    assert all('/.venv-training/bin/python' in r['executable'] for r in installs)
    if reuse:
        assert installs == []
        assert not any(r['args'][:2] == ['-m', 'venv'] for r in rows)
        assert hashlib.sha256(reused_python.read_bytes()).hexdigest() == base_hash
        assert not (job / '.venv-training').exists()
    pilots = [r for r in rows if r['args'] and r['args'][0].endswith('qualify_training.py')]
    assert len(pilots) == (0 if effective_failure == 'install' else 1)
    archive = cmsc / (name.replace('training-capacity-', 'training-capacity-results-') + '.tar.gz')
    with tarfile.open(archive) as handle:
        names = handle.getnames()
        receipt = json.load(handle.extractfile('results/runner_exit.json'))
        assert receipt['script_exit_code'] == result.returncode
        assert receipt['input_hash_recheck_exit_code'] == 0
        assert not any('.venv' in name for name in names)
        if failure == 'pilot':
            assert json.load(handle.extractfile('results/pilot_exit.json'))['pilot_exit_code'] == 124
            assert 'results/capacity/memory_ceiling_probe.json' in names
