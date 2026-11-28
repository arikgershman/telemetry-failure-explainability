#!/usr/bin/env python
"""Freeze a review-pending pilot, then package only genuine imported preferences.

Both operations are CPU-only and cache-only. Staging does not create training
preferences. Finalization retains human assertions, validates original splits,
and audits both complete alternatives without truncation before publishing a
transfer. CUDA qualification and training remain explicit target-machine work.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

if __name__ == '__main__':
    sys.dont_write_bytecode = True

from package_training_capacity import archive_tree, fingerprint, write_json
from telemetry_reasoning.eval.review import check_sources, loads, read_jsonl, verify_packet
from telemetry_reasoning.models.preference_review import import_preference_decisions
from telemetry_reasoning.models.training import check_training, load_training_config
from telemetry_reasoning.models.training_data import _split_index, prepare_training_data, verify_training_data


TRAINING_CONFIG = 'configs/training-dpo-pilot-49k-v1.yaml'
INFERENCE_CONFIG = 'configs/llm-dpo-pilot-49k-v1.yaml'
REQUIRED_SOURCE = (TRAINING_CONFIG, INFERENCE_CONFIG, 'configs/tokenizer-llama31.json',
                   'scripts/run_dpo_pilot.sh', 'scripts/execute_dpo_pilot.py',
                   'scripts/compare_dpo_pilot.py', 'scripts/prepare_dpo_run.py')


def _relative(name):
    path = PurePosixPath(name)
    if (not isinstance(name, str) or not name or path.is_absolute() or '..' in path.parts
            or '\\' in name or path.as_posix() != name or '\n' in name or '\r' in name):
        raise ValueError('unsafe relative payload path')
    return path


def _file(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'input must be a regular, non-symlink file: {path}')
    for parent in path.parents:
        if parent.is_symlink():
            raise ValueError(f'input path contains a symlink: {path}')
    return path


def _inventory(directory, *, exclude_top=()):
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError('payload must be a real directory')
    result = {}
    for path in sorted(directory.rglob('*')):
        if path.relative_to(directory).parts[0] in exclude_top:
            continue
        if path.is_symlink():
            raise ValueError('payload symlinks are prohibited')
        if path.is_file():
            result[path.relative_to(directory).as_posix()] = fingerprint(path)
    return result


def _copy(source, destination, originals=None):
    source = _file(source)
    before = fingerprint(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    destination.chmod(0o755 if source.stat().st_mode & 0o111 else 0o644)
    if fingerprint(destination) != before or fingerprint(source) != before:
        raise ValueError('source changed while copying')
    if originals is not None:
        originals[str(source.resolve())] = before


def _git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args]).decode()


def _source_names(root):
    tracked = set(_git(root, 'ls-files', '-z').split('\0')) - {''}
    extras = set(_git(root, 'ls-files', '--others', '--exclude-standard', '-z', '--',
                      'src', 'scripts', 'tests', 'configs', 'docs').split('\0')) - {''}
    names = []
    for name in sorted(tracked | extras):
        _relative(name)
        path = root / name
        if (name.startswith(('runs/', '.git/', '.venv/')) or '__pycache__' in Path(name).parts
                or name.endswith(('.pyc', '.pyo'))):
            continue
        if path.is_symlink():
            raise ValueError(f'source symlink is prohibited: {name}')
        if path.is_file():
            names.append(name)
    return names


def _fresh(path):
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise ValueError('output directory must be absent')
    return path.resolve()


def _pilot(pilot_dir):
    """Validate packet and preparation bytes, then independently recover splits."""
    pilot = Path(pilot_dir).resolve()
    preparation = loads(_file(pilot / 'preparation.json').read_bytes())
    if (preparation.get('status') != 'ready_for_preference_annotation'
            or preparation.get('human_decisions') != 0
            or preparation.get('training_eligible') is not False
            or preparation.get('test_data_used') is not False):
        raise ValueError('use the original ready-for-annotation pilot, without training admissions')
    check_sources(preparation['inputs'])
    for name, expected in preparation['artifacts'].items():
        _relative(name)
        measured = fingerprint(_file(pilot / name))
        if any(measured[key] != expected.get(key) for key in ('sha256', 'size_bytes')):
            raise ValueError(f'pilot preparation artifact changed: {name}')
    packet = verify_packet(pilot / 'packet', 'preference_review')
    cohort = loads((pilot / 'cohort.json').read_bytes())
    dataset = loads(_file(packet['manifest_path']).read_bytes())
    if (packet.get('review_mode') != 'correction' or packet.get('variants') != ['main']
            or packet.get('prompt_serialization') != 'telemetry_columnar_v1'
            or cohort.get('synthetic') is not False or cohort.get('test_data_used') is not False
            or cohort.get('context_tokens') != 49152
            or dataset.get('release_status') != 'certified'
            or dataset.get('certification', {}).get('status') != 'certified'
            or cohort.get('dataset_manifest_sha256') != fingerprint(packet['manifest_path'])['sha256']):
        raise ValueError('pilot requires certified original train/dev data and the 49k correction protocol')
    index = _split_index(dataset)
    selected = {}
    for row in cohort['pairs']:
        key = row['task'], row['pair_id']
        actual = index.get(key)
        if (key in selected or actual is None or row['split'] not in ('train', 'dev')
                or (row['split'], str(row['initial_condition_id']))
                != (actual['split'], actual['initial_condition_id'])):
            raise ValueError('cohort contains duplicate, test, unknown or reassigned original splits')
        selected[key] = row
    if (not selected or dict(Counter(r['split'] for r in selected.values())) != cohort.get('counts')
            or not all(cohort['counts'].get(split, 0) > 0 for split in ('train', 'dev'))):
        raise ValueError('pilot must retain nonempty train and dev coverage')
    private = read_jsonl(pilot / 'packet/private_key.jsonl')
    private_keys = [(r['task'], r['pair_id']) for r in private]
    if len(set(private_keys)) != len(private_keys) or set(private_keys) != set(selected):
        raise ValueError('packet must cover exactly the frozen cohort')
    for row in private:
        declared = selected[row['task'], row['pair_id']]
        if (row['model_variant'] != 'main' or row['split'] != declared['split']
                or str(row['initial_condition_id']) != str(declared['initial_condition_id'])
                or row['prompt_sha256'] != declared['prompt_sha256']):
            raise ValueError('packet original split/prompt differs from cohort')
    return pilot, preparation, packet, cohort, private


def _plan(cohort):
    return {'schema_version': 1, 'kind': 'reviewed_dpo_pilot', 'status': 'awaiting_reviews',
            'variant': 'main', 'training_config': 'source/' + TRAINING_CONFIG,
            'inference_config': 'source/' + INFERENCE_CONFIG, 'data_dir': 'inputs/reviewed-data',
            'tokenizer_dir': 'inputs/tokenizer', 'dataset_manifest': 'inputs/dataset_manifest.json',
            'cohort': 'inputs/cohort.json', 'evaluation_root': 'inputs/evaluation',
            'selected_counts': cohort['counts'], 'context_tokens': 49152,
            'evaluation_split': 'dev', 'test_data_used': False, 'training_executed': False,
            'qualified_for_project_training': False,
            'comparison': 'same fixed dev prompts, NF4 base control versus trained adapter',
            'quality_claim': 'small exploratory pilot; no improvement is assumed'}


def stage_run(root, pilot_dir, output_dir, tokenizer_dir=None):
    """Snapshot an annotation-ready pilot without fabricating any decisions."""
    root, output = Path(root).resolve(), _fresh(output_dir)
    pilot, preparation, packet, cohort, private = _pilot(pilot_dir)
    tokenizer_dir = (Path(tokenizer_dir) if tokenizer_dir else
                     root / 'data/raw/tokenizers/llama31-8b-0e9e39f')
    if output.is_relative_to(Path(packet['bt_dir']).resolve()):
        raise ValueError('output must be outside the immutable BT input tree')
    names = _source_names(root)
    if any(name not in names for name in REQUIRED_SOURCE):
        raise ValueError('required DPO source/config/runner files are missing')
    config = load_training_config(root / TRAINING_CONFIG)
    if config.profile != 'cuda_bnb_nf4_dpo_20261120' or config.max_length != 49152:
        raise ValueError('DPO pilot requires the explicit NF4 49152-token training profile')
    lock = loads((root / 'configs/tokenizer-llama31.json').read_bytes())
    if (lock['model_id'], lock['revision']) != (config.model_id, config.revision):
        raise ValueError('tokenizer identity differs from training config')
    for name, expected in lock['files'].items():
        _relative(name)
        if fingerprint(_file(tokenizer_dir / name)) != expected:
            raise ValueError('pinned tokenizer bytes differ')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.' + output.name + '-', dir=output.parent))
    originals = {}
    try:
        for name in names:
            _copy(root / name, temporary / 'source' / name, originals)
        source_receipt = {'schema_version': 1, 'snapshot_kind': 'exact_working_tree_files_v1',
                          'git_revision': _git(root, 'rev-parse', 'HEAD').strip(),
                          'working_tree_status': _git(root, 'status', '--porcelain'),
                          'files': _inventory(temporary / 'source')}
        archive_tree(temporary / 'source', temporary / 'source.tar')
        source_receipt['archive'] = fingerprint(temporary / 'source.tar')
        write_json(temporary / 'source.json', source_receipt)
        _copy(root / 'scripts/run_dpo_pilot.sh', temporary / 'run_dpo_pilot.sh')
        _copy(packet['manifest_path'], temporary / 'inputs/dataset_manifest.json', originals)
        _copy(pilot / 'cohort.json', temporary / 'inputs/cohort.json', originals)
        for name in lock['files']:
            _copy(tokenizer_dir / name, temporary / 'inputs/tokenizer' / name, originals)
        # Only dev BTs are generation inputs. Train preferences never become an
        # inference/evaluation cohort, and held-out test files are never copied.
        for row in private:
            if row['split'] == 'dev':
                _copy(row['bt']['path'], temporary / 'inputs/evaluation' / row['task'] /
                      'bt' / ('pair_' + row['pair_id'] + '_bt.json'), originals)
        for name in ('blinded.jsonl', 'private_key.jsonl', 'packet_manifest.json', 'decisions_template.jsonl'):
            _copy(pilot / 'packet' / name, temporary / 'review-packet' / name, originals)
        _copy(pilot / 'preparation.json', temporary / 'review-packet/preparation.json', originals)
        for source in [*packet['sources'], *preparation['inputs'], *preparation['artifacts'].values()]:
            path = _file(source['path'])
            originals[str(path.resolve())] = fingerprint(path)
        write_json(temporary / 'plan.json', _plan(cohort))
        manifest = {'schema_version': 1, 'kind': 'review_pending_dpo_staging',
                    'status': 'awaiting_reviews', 'training_executed': False,
                    'root': str(root), 'pilot_dir': str(pilot), 'packet_id': packet['packet_id'],
                    'originals': originals, 'files': _inventory(temporary)}
        for path, expected in originals.items():
            if fingerprint(_file(path)) != expected:
                raise ValueError('original input/source changed during staging')
        write_json(temporary / 'staging_manifest.json', manifest)
        if output.exists() or output.is_symlink():
            raise ValueError('output directory appeared during staging')
        os.rename(temporary, output)
        return manifest
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def verify_staging(staged_dir, pilot_dir):
    stage = Path(staged_dir)
    manifest = loads(_file(stage / 'staging_manifest.json').read_bytes())
    if (manifest.get('schema_version') != 1 or manifest.get('kind') != 'review_pending_dpo_staging'
            or manifest.get('status') != 'awaiting_reviews' or manifest.get('training_executed') is not False
            or manifest.get('pilot_dir') != str(Path(pilot_dir).resolve())):
        raise ValueError('staging manifest is not the original review-pending pilot')
    measured = _inventory(stage)
    measured.pop('staging_manifest.json', None)
    if measured != manifest['files']:
        raise ValueError('staged payload file set or bytes changed')
    for name, expected in manifest['originals'].items():
        if fingerprint(_file(name)) != expected:
            raise ValueError(f'original input/source changed after staging: {name}')
    root = Path(manifest['root'])
    source = loads((stage / 'source.json').read_bytes())
    if set(_source_names(root)) != set(source['files']):
        raise ValueError('working-tree source file set changed after staging')
    return manifest


def _write_sums(directory):
    entries = _inventory(directory)
    if 'SHA256SUMS' in entries:
        raise ValueError('checksum publication must be fresh')
    (directory / 'SHA256SUMS').write_text(''.join(
        f"{details['sha256']}  {name}\n" for name, details in entries.items()), encoding='utf-8')


def verify_payload(root, *, require_reviews=True):
    """Verify a portable reviewed payload without consulting unavailable paths."""
    if require_reviews is not True:
        raise ValueError('portable execution always requires actual reviewed preferences')
    root = Path(root)
    expected = {}
    for line in _file(root / 'SHA256SUMS').read_text().splitlines():
        if not re.fullmatch(r'[0-9a-f]{64}  [^\n]+', line):
            raise ValueError('invalid payload checksum entry')
        digest, name = line.split('  ', 1)
        _relative(name)
        if name in expected or name == 'SHA256SUMS':
            raise ValueError('duplicate or self-referencing checksum entry')
        expected[name] = digest
    actual = _inventory(root, exclude_top=('results',))
    actual.pop('SHA256SUMS', None)
    if {name: value['sha256'] for name, value in actual.items()} != expected:
        raise ValueError('transfer payload file set or checksums differ')
    source = loads((root / 'source.json').read_bytes())
    if _inventory(root / 'source') != source['files']:
        raise ValueError('frozen source file set or bytes differ')
    if fingerprint(root / 'source.tar') != source['archive']:
        raise ValueError('frozen source archive changed')
    transfer = loads((root / 'transfer_manifest.json').read_bytes())
    plan = loads((root / 'plan.json').read_bytes())
    if (transfer.get('kind') != 'reviewed_dpo_pilot' or transfer.get('training_executed') is not False
            or transfer.get('qualified_for_project_training') is not False
            or transfer.get('plan') != fingerprint(root / 'plan.json')
            or transfer.get('source_manifest') != fingerprint(root / 'source.json')
            or plan.get('status') != 'ready_for_reviewed_dpo_pilot'
            or plan.get('test_data_used') is not False
            or (root / 'run_dpo_pilot.sh').read_bytes() != (root / 'source/scripts/run_dpo_pilot.sh').read_bytes()):
        raise ValueError('portable plan/source/runner/training-admission contract differs')
    data = verify_training_data(root / 'inputs/reviewed-data', check_inputs=False)
    if (data['preference_mode'] != 'human_reviewed'
            or data['training_acceptance'] != 'reviewed_annotations_supplied'
            or not all(data['rows'].get(split, 0) > 0 for split in ('train', 'dev'))
            or transfer.get('reviewed_training_manifest') != fingerprint(root / 'inputs/reviewed-data/training_manifest.json')):
        raise ValueError('transfer does not contain usable reviewed train and dev data')
    return {'status': 'verified_portable_reviewed_payload', 'sha256sum_files': len(expected),
            'source_files_verified': len(source['files']), 'rows': data['rows'],
            'training_executed': False, 'qualified_for_project_training': False}


def verify_transfer(archive_path, expected_name):
    _relative(expected_name)
    if len(PurePosixPath(expected_name).parts) != 1:
        raise ValueError('expected archive root must be one directory name')
    with tempfile.TemporaryDirectory(prefix='cmsc723-dpo-verify-') as temporary:
        target = Path(temporary).resolve()
        with tarfile.open(archive_path, 'r:gz') as archive:
            seen = set()
            for member in archive.getmembers():
                path = _relative(member.name)
                if (not member.isfile() or member.name in seen or len(path.parts) < 2
                        or path.parts[0] != expected_name or path.parts[1] in ('results', '.venv-training')):
                    raise ValueError('unsafe, duplicate or unexpected transfer member')
                seen.add(member.name)
            archive.extractall(target, filter='data')
        result = verify_payload(target / expected_name)
        return {**result, 'status': 'verified_fresh_extraction', 'archive': fingerprint(archive_path)}


def finalize_run(staged_dir, pilot_dir, decisions, output_dir):
    """Import genuine decisions locally, audit exact tokens, then publish a tar."""
    output = _fresh(output_dir)
    if not re.fullmatch(r'dpo-pilot-[0-9]{8}-r[0-9]+', output.name):
        raise ValueError('use a fresh dpo-pilot-YYYYMMDD-rN output directory')
    stage = Path(staged_dir).resolve()
    staged = verify_staging(stage, pilot_dir)
    pilot, _, packet, cohort, _ = _pilot(pilot_dir)
    if packet['packet_id'] != staged['packet_id']:
        raise ValueError('review packet changed after staging')
    if not decisions:
        raise ValueError('actual completed human decisions are required')
    for path in decisions:
        _file(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.' + output.name + '-', dir=output.parent))
    try:
        payload = temporary / output.name
        shutil.copytree(stage, payload)
        imported = payload / 'reviews/imported'
        report = import_preference_decisions(pilot / 'packet', list(decisions), imported)
        if report['training_acceptance'] != 'reviewed_annotations_supplied':
            raise ValueError('reviews are incomplete/disputed or lack ordered train and dev preferences')
        for index, path in enumerate(decisions, 1):
            _copy(path, payload / 'reviews/submitted' / f'decisions-{index:03d}.jsonl')
        # Formatting uses the original, locally verifiable packet sources. The
        # published export can subsequently verify its own portable bytes.
        formatted = payload / 'inputs/reviewed-data'
        data = prepare_training_data(packet['bt_dir'], imported / 'reviewed.jsonl',
            packet['manifest_path'], formatted, bt_subdir=packet['bt_subdir'],
            template_dir=packet['template_dir'], config_path=stage / 'source' / TRAINING_CONFIG,
            prompt_serialization='telemetry_columnar_v1', response_serialization='observed_json_v2')
        allowed = {(r['task'], r['pair_id']): r['split'] for r in cohort['pairs']}
        for row in read_jsonl(formatted / 'records.jsonl'):
            if allowed.get((row['task'], row['pair_id'])) != row['split']:
                raise ValueError('imported preference lies outside the frozen original cohort')
        check, _ = check_training(formatted, stage / 'source' / TRAINING_CONFIG, 'main',
            temporary / 'not-launched', check_original_inputs=True,
            tokenizer_dir=stage / 'inputs/tokenizer')
        preflight = check.get('tokenizer_preflight')
        if not preflight or not preflight.get('token_lengths'):
            raise ValueError('exact complete-pair tokenizer audit was not performed')
        write_json(payload / 'cpu-training-check.json', check)
        write_json(payload / 'token-audit.json', {**preflight, 'truncation': False,
                   'reviewed_sequences_audited': True, 'weights_loaded': False, 'device_initialized': False})
        plan = _plan(cohort)
        plan.update(status='ready_for_reviewed_dpo_pilot', reviewed_counts=data['rows'],
                    nonordered_items=report['nonordered_items'], packet_id=packet['packet_id'])
        write_json(payload / 'plan.json', plan)
        write_json(payload / 'transfer_manifest.json', {
            'schema_version': 1, 'kind': 'reviewed_dpo_pilot', 'training_executed': False,
            'qualified_for_project_training': False, 'test_data_used': False,
            'source_manifest': fingerprint(payload / 'source.json'),
            'plan': fingerprint(payload / 'plan.json'),
            'reviewed_training_manifest': fingerprint(formatted / 'training_manifest.json'),
            'staging_manifest': fingerprint(stage / 'staging_manifest.json'),
            'reviewer_assertions': 'Original named human assertions retained; quality/identity not independently certified.',
            'next_target_step': 'matched NF4 baseline, exact reviewed-data CUDA qualification, DPO, adapter dev comparison'})
        # Guard against changes during the potentially lengthy CPU audit.
        verify_staging(stage, pilot)
        check_sources(report['sources'])
        _write_sums(payload)
        archive = temporary / (output.name + '.tar.gz')
        archive_tree(payload, archive, prefix=output.name + '/', compressed=True)
        (temporary / (archive.name + '.sha256')).write_text(
            f"{fingerprint(archive)['sha256']}  {archive.name}\n", encoding='utf-8')
        verified = verify_transfer(archive, output.name)
        write_json(temporary / 'transfer-verification.json', verified)
        if output.exists() or output.is_symlink():
            raise ValueError('output directory appeared during finalization')
        os.rename(temporary, output)
        return {**verified, 'output_dir': str(output), 'archive_path': str(output / archive.name)}
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    stage = commands.add_parser('stage', help='freeze code and fixed dev inputs while reviews are pending')
    stage.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    stage.add_argument('--pilot-dir', type=Path, required=True)
    stage.add_argument('--output-dir', type=Path, required=True)
    stage.add_argument('--tokenizer-dir', type=Path)
    final = commands.add_parser('finalize', help='import completed genuine reviews and produce a verified transfer')
    final.add_argument('--staged-dir', type=Path, required=True)
    final.add_argument('--pilot-dir', type=Path, required=True)
    final.add_argument('--decisions', type=Path, nargs='+', required=True)
    final.add_argument('--output-dir', type=Path, required=True)
    args = vars(parser.parse_args(argv))
    command = args.pop('command')
    report = stage_run(**args) if command == 'stage' else finalize_run(**args)
    print(json.dumps({key: report[key] for key in ('status', 'training_executed')}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
