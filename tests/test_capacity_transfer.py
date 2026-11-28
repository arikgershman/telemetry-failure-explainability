"""R08 transfer freezes working bytes and rejects corrupt or extra payloads."""
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tarfile

import pytest

SPEC = importlib.util.spec_from_file_location('capacity_transfer', Path(__file__).resolve().parents[1] / 'scripts/package_training_capacity.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.fixture
def transfer(tmp_path):
    root = tmp_path / 'repo'
    root.mkdir()
    subprocess.run(['git', 'init', '-q', str(root)], check=True)
    files = {'scripts/run_training_capacity.sh': '#!/bin/bash\nexit 0\n',
             'scripts/verify_training_capacity.py': '# fixture\n',
             'src/telemetry_reasoning/models/training_qualification.py': '# old fixture\n',
             'configs/training-qualification-qlora-v1.yaml': 'training: {}\n',
             'configs/training-qualification-qlora-v1.requirements.txt': '# fixture pins\n'}
    for name, value in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)
    subprocess.run(['git', '-C', str(root), 'add', '.'], check=True)
    subprocess.run(['git', '-C', str(root), '-c', 'user.email=fixture@example.invalid', '-c', 'user.name=Fixture',
                    'commit', '-qm', 'fixture'], check=True)
    # Freeze must include modifications and new implementation files, not just HEAD.
    (root / 'src/telemetry_reasoning/models/training_qualification.py').write_text('# changed fixture\n')
    (root / 'scripts/new_helper.py').write_text('# new fixture\n')
    baseline = tmp_path / 'baseline.json'
    baseline.write_text(json.dumps({'schema_version': 1, 'synthetic': True,
        'qualified_for_project_training': False, 'probe_lengths': MODULE.LENGTHS,
        'completion_tokens': 512, 'maximum_optimizer_steps': 4}))
    output = tmp_path / 'training-capacity-20261122-r08'
    report = MODULE.package(root, output, baseline)
    return root, output, report


def test_exact_dirty_source_and_fresh_extraction_are_verified(transfer):
    root, output, report = transfer
    assert report['status'] == 'verified_fresh_extraction'
    assert report['source_files_verified'] == 6
    assert report['gpu_execution'] == 'not_launched'
    assert report['qualified_for_project_training'] is False
    source = json.loads((output / 'source.json').read_text())
    assert source['snapshot_kind'] == 'exact_working_tree_files_v1' and source['working_tree_status']
    assert (output / 'source/scripts/new_helper.py').read_bytes() == (root / 'scripts/new_helper.py').read_bytes()
    assert (output / 'source/src/telemetry_reasoning/models/training_qualification.py').read_text() == '# changed fixture\n'
    with pytest.raises(ValueError, match='absent'):
        MODULE.package(root, output, output / 'shape_plan.json')


@pytest.mark.parametrize('problem', ['changed', 'extra', 'duplicate', 'traversal', 'symlink'])
def test_transfer_corruption_and_unsafe_members_are_rejected(transfer, tmp_path, problem):
    _, output, _ = transfer
    original = output / 'transfer' / (output.name + '.tar.gz')
    corrupted = tmp_path / 'corrupted.tar.gz'
    with tarfile.open(original, 'r:gz') as source, tarfile.open(corrupted, 'w:gz') as destination:
        members = source.getmembers()
        for member in members:
            data = source.extractfile(member).read()
            if problem == 'changed' and member.name.endswith('/source/scripts/new_helper.py'):
                data += b'# changed after hashing\n'
                member.size = len(data)
            destination.addfile(member, io.BytesIO(data))
        if problem != 'changed':
            name = {'extra': output.name + '/extra', 'duplicate': members[0].name,
                    'traversal': output.name + '/../escape', 'symlink': output.name + '/link'}[problem]
            info = tarfile.TarInfo(name)
            if problem == 'symlink':
                info.type, info.linkname = tarfile.SYMTYPE, '/etc/passwd'
                destination.addfile(info)
            else:
                info.size = 3
                destination.addfile(info, io.BytesIO(b'bad'))
    with pytest.raises(ValueError):
        MODULE.verify_transfer(corrupted, output.name)
