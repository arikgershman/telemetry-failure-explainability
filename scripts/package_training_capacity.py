#!/usr/bin/env python
"""Freeze and independently re-extract a user-executed R08 capacity transfer.

The source manifest describes exact working-tree bytes, including uncommitted
implementation files. A Git revision is ancestry, not a claim of a clean tree.
No network access, GPU execution, package installation or Git mutation occurs.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile


LENGTHS = [24576, 32768, 49152, 57344]
ALLOCATOR_POLICY = {'schema_version': 1, 'backend': 'native', 'environment': {
    'PYTORCH_ALLOC_CONF': 'expandable_segments:True', 'PYTORCH_CUDA_ALLOC_CONF': None,
    'PYTORCH_NO_CUDA_MEMORY_CACHING': None}}


def fingerprint(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return {'sha256': digest.hexdigest(), 'size_bytes': path.stat().st_size}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def archive_tree(directory, destination, *, prefix='', compressed=False):
    def write(handle):
        with tarfile.open(fileobj=handle, mode='w') as archive:
            for path in sorted(directory.rglob('*')):
                if path.is_symlink():
                    raise ValueError('source/payload symlinks are prohibited')
                if not path.is_file():
                    continue
                info = archive.gettarinfo(str(path), arcname=prefix + path.relative_to(directory).as_posix())
                info.mtime = 0
                info.uid = info.gid = 0
                info.uname = info.gname = ''
                info.mode = 0o755 if path.stat().st_mode & 0o111 else 0o644
                with path.open('rb') as source:
                    archive.addfile(info, source)
    with destination.open('wb') as raw:
        if compressed:
            with gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as handle:
                write(handle)
        else:
            write(raw)


def verify_transfer(archive_path, expected_name):
    with tempfile.TemporaryDirectory(prefix='cmsc723-r08-verify-') as temporary:
        target = Path(temporary)
        with tarfile.open(archive_path, 'r:gz') as archive:
            seen = set()
            for member in archive.getmembers():
                path = Path(member.name)
                if (not member.isfile() or member.name in seen or path.is_absolute() or '..' in path.parts
                        or '\\' in member.name or len(path.parts) < 2 or path.parts[0] != expected_name):
                    raise ValueError('unsafe, duplicate or unexpected transfer member')
                seen.add(member.name)
            archive.extractall(target, filter='data')
        root = target / expected_name
        expected = {}
        for line in (root / 'SHA256SUMS').read_text().splitlines():
            if not re.fullmatch(r'[0-9a-f]{64}  [^\n]+', line):
                raise ValueError('invalid payload checksum entry')
            digest, name = line.split('  ', 1)
            rel = Path(name)
            if rel.is_absolute() or '..' in rel.parts or '\\' in name or name in expected:
                raise ValueError('unsafe or duplicate payload checksum path')
            expected[name] = digest
        actual = {p.relative_to(root).as_posix(): fingerprint(p)['sha256'] for p in root.rglob('*')
                  if p.is_file() and p != root / 'SHA256SUMS'}
        if actual != expected:
            raise ValueError('transfer payload file set or checksums differ')
        source = json.loads((root / 'source.json').read_bytes())
        measured = {p.relative_to(root / 'source').as_posix(): fingerprint(p)
                    for p in (root / 'source').rglob('*') if p.is_file()}
        if measured != source['files']:
            raise ValueError('frozen source file set or bytes differ')
        manifest = json.loads((root / 'transfer_manifest.json').read_bytes())
        plan = json.loads((root / 'shape_plan.json').read_bytes())
        if (plan.get('probe_lengths') != LENGTHS or plan.get('completion_tokens') != 512
                or plan.get('allocator_policy') != ALLOCATOR_POLICY
                or manifest.get('shape_plan') != fingerprint(root / 'shape_plan.json')
                or manifest.get('source_manifest') != fingerprint(root / 'source.json')
                or (root / 'run_training_capacity.sh').read_bytes() != (root / 'source/scripts/run_training_capacity.sh').read_bytes()):
            raise ValueError('transfer source/runner/shape/allocator contract differs')
        return {'status': 'verified_fresh_extraction', 'archive': fingerprint(archive_path),
                'sha256sum_files': len(expected), 'total_extracted_files': len(actual) + 1,
                'source_files_verified': len(measured), 'exact_source_file_set': True,
                'source_revision': source['git_revision'], 'source_snapshot_kind': source['snapshot_kind'],
                'shape_plan': fingerprint(root / 'shape_plan.json'), 'allocator_policy': ALLOCATOR_POLICY,
                'gpu_execution': 'not_launched', 'qualified_for_project_training': False}


def package(root, output_dir, baseline_plan):
    root, output, baseline_plan = map(lambda p: Path(p).resolve(), (root, output_dir, baseline_plan))
    if not re.fullmatch(r'training-capacity-[0-9]{8}-r08', output.name):
        raise ValueError('use a fresh training-capacity-YYYYMMDD-r08 directory')
    if output.exists():
        raise ValueError('capacity preparation output must be absent')
    plan = json.loads(baseline_plan.read_bytes())
    if (plan.get('synthetic') is not True or plan.get('qualified_for_project_training') is not False
            or plan.get('probe_lengths') != LENGTHS or plan.get('completion_tokens') != 512
            or plan.get('maximum_optimizer_steps') != 4 or 'allocator_policy' in plan):
        raise ValueError('use the original unchanged R07 synthetic shape plan')
    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args])
    revision = git('rev-parse', 'HEAD').decode().strip()
    tracked = set(git('ls-files', '-z').decode().split('\0')) - {''}
    extras = set(git('ls-files', '--others', '--exclude-standard', '-z', '--', 'src', 'scripts', 'tests', 'configs', 'docs').decode().split('\0')) - {''}
    names = sorted(name for name in tracked | extras if not name.startswith(('runs/', '.git/', '.venv/'))
                   and '__pycache__' not in Path(name).parts and not name.endswith(('.pyc', '.pyo')))
    # Capture status before creating generated artifacts.
    status = git('status', '--porcelain').decode()
    output.mkdir(parents=True)
    source = output / 'source'
    source.mkdir()
    for name in names:
        path = root / name
        if path.is_symlink():
            raise ValueError(f'source symlink is not a portable frozen file: {name}')
        if not path.is_file():
            continue  # A submodule directory or an explicitly deleted tracked file.
        destination = source / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        destination.chmod(0o755 if path.stat().st_mode & 0o111 else 0o644)
    for name in ('scripts/run_training_capacity.sh', 'scripts/verify_training_capacity.py',
                 'src/telemetry_reasoning/models/training_qualification.py',
                 'configs/training-qualification-qlora-v1.yaml', 'configs/training-qualification-qlora-v1.requirements.txt'):
        if not (source / name).is_file():
            raise ValueError(f'missing required frozen source: {name}')
    archive_tree(source, output / 'source.tar')
    source_manifest = {'git_revision': revision, 'snapshot_kind': 'exact_working_tree_files_v1',
        'working_tree_status': status, 'archive': fingerprint(output / 'source.tar'),
        'files': {p.relative_to(source).as_posix(): fingerprint(p) for p in sorted(source.rglob('*')) if p.is_file()}}
    write_json(output / 'source.json', source_manifest)
    plan['allocator_policy'] = ALLOCATOR_POLICY
    write_json(output / 'shape_plan.json', plan)
    transfer = output / 'transfer'
    stage = transfer / 'stage' / output.name
    stage.mkdir(parents=True)
    shutil.copytree(source, stage / 'source')
    for name in ('source.json', 'shape_plan.json'):
        shutil.copyfile(output / name, stage / name)
    shutil.copyfile(source / 'scripts/run_training_capacity.sh', stage / 'run_training_capacity.sh')
    write_json(stage / 'transfer_manifest.json', {'schema_version': 1,
        'kind': 'synthetic_capacity_allocator_retry', 'source_revision': revision,
        'source_manifest': fingerprint(stage / 'source.json'), 'shape_plan': fingerprint(stage / 'shape_plan.json'),
        'baseline_shape_plan': fingerprint(baseline_plan), 'allocator_policy': ALLOCATOR_POLICY,
        'reused_training_environment': '~/CMSC723/training-capacity-20261121-r06/.venv-training',
        'model_workload_changed': False, 'gpu_execution': 'not_launched', 'qualified_for_project_training': False})
    payloads = [p for p in sorted(stage.rglob('*')) if p.is_file()]
    (stage / 'SHA256SUMS').write_text(''.join(f"{fingerprint(p)['sha256']}  {p.relative_to(stage).as_posix()}\n" for p in payloads))
    archive = transfer / (output.name + '.tar.gz')
    archive_tree(stage, archive, prefix=output.name + '/', compressed=True)
    (transfer / (archive.name + '.sha256')).write_text(f"{fingerprint(archive)['sha256']}  {archive.name}\n")
    verified = verify_transfer(archive, output.name)
    verified['archive']['path'] = str(archive)
    write_json(output / 'transfer-verification.json', verified)
    write_json(output / 'readiness.json', {**verified, 'status': 'ready_for_user_capacity_retry',
        'reviews_required_for_synthetic_capacity': False, 'reviewed_data_training_executed': False})
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--baseline-plan', type=Path, required=True)
    report = package(**vars(parser.parse_args()))
    print(json.dumps({k: report[k] for k in ('status', 'source_files_verified', 'sha256sum_files', 'gpu_execution')}))


if __name__ == '__main__':
    main()
