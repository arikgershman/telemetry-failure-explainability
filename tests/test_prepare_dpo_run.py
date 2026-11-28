"""CPU-only staging and genuine-decision import boundary using explicit fixtures.

The fixture assertions test provenance machinery; they are never project
annotations and do not establish actual model quality or GPU readiness.
"""
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

from test_review_candidates import candidate_sources, training_case  # noqa: F401
from telemetry_reasoning.eval.review import fingerprint, read_jsonl
from telemetry_reasoning.models.preference_review import export_preference_packet
from telemetry_reasoning.models.review_candidates import prepare_candidates

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
SPEC = importlib.util.spec_from_file_location('prepare_dpo_run', ROOT / 'scripts/prepare_dpo_run.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class FixtureTokenizer:
    """Character tokenizer only for exercising real complete-sequence audits."""
    chat_template = 'explicit fixture, not the model tokenizer'
    eos_token_id = 3

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is False
        result = ''.join('<' + row['role'] + '>' + row['content'] +
                         ('\x03' if row['role'] == 'assistant' else '') for row in messages)
        return result + '<assistant>' if add_generation_prompt else result

    def __call__(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return {'input_ids': [ord(char) for char in text]}


@pytest.fixture
def staged(candidate_sources, tmp_path, monkeypatch):
    data = candidate_sources
    # These explicit test certifications are assertions about fixtures only.
    data['manifest']['release_status'] = 'certified'
    data['manifest']['certification']['status'] = 'certified'
    data['write']()
    data['cohort'].update(context_tokens=49152,
                          dataset_manifest_sha256=fingerprint(data['manifest_path'])['sha256'])
    pilot = tmp_path / 'pilot'
    pilot.mkdir()
    cohort_path = pilot / 'cohort.json'
    cohort_path.write_text(json.dumps(data['cohort']))
    data['index']['source_cohort'] = {key: fingerprint(cohort_path)[key] for key in ('sha256', 'size_bytes')}
    data['index_path'].write_text(json.dumps(data['index']))
    candidates = tmp_path / 'prepared'
    prepare_candidates(data['index_path'], cohort_path, data['manifest_path'], data['root'], candidates,
                       review_mode='correction')
    packet = pilot / 'packet'
    export_preference_packet(data['root'], candidates / 'candidates.jsonl', data['manifest_path'], packet,
        scope='Explicit synthetic fixture assertions, never actual project reviews.', cohort=cohort_path,
        prompt_serialization='telemetry_columnar_v1', review_mode='correction')
    prep = {'status': 'ready_for_preference_annotation', 'human_decisions': 0, 'training_eligible': False,
            'test_data_used': False, 'inputs': [fingerprint(data['manifest_path'])],
            'artifacts': {p.relative_to(pilot).as_posix(): fingerprint(p) for p in pilot.rglob('*') if p.is_file()}}
    (pilot / 'preparation.json').write_text(json.dumps(prep))
    root = tmp_path / 'repo'
    root.mkdir()
    subprocess.run(['git', 'init', '-q', str(root)], check=True)
    config = (ROOT / 'configs/training-qualification-qlora-pilot-49k-v1.yaml').read_text()
    (root / 'configs').mkdir()
    (root / MODULE.TRAINING_CONFIG).write_text(config)
    (root / MODULE.INFERENCE_CONFIG).write_text('llm: {}\n')
    tokenizer = tmp_path / 'tokenizer'
    tokenizer.mkdir()
    (tokenizer / 'tokenizer.json').write_text('explicit fixture tokenizer bytes')
    lock = {'model_id': 'meta-llama/Llama-3.1-8B-Instruct',
            'revision': '0e9e39f249a16976918f6564b8830bc894c89659',
            'files': {'tokenizer.json': MODULE.fingerprint(tokenizer / 'tokenizer.json')}}
    (root / 'configs/tokenizer-llama31.json').write_text(json.dumps(lock))
    for name in MODULE.REQUIRED_SOURCE:
        if (root / name).exists():
            continue
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text('#!/bin/bash\nexit 0\n' if name.endswith('.sh') else '# fixture source\n')
    subprocess.run(['git', '-C', str(root), 'add', '.'], check=True)
    subprocess.run(['git', '-C', str(root), '-c', 'user.email=fixture@example.invalid', '-c', 'user.name=Fixture',
                    'commit', '-qm', 'fixture'], check=True)
    # Modified and untracked working bytes must both survive the source freeze.
    (root / 'scripts/execute_dpo_pilot.py').write_text('# modified fixture\n')
    (root / 'scripts/new_fixture.py').write_text('# new fixture\n')
    import telemetry_reasoning.experiments as experiments
    monkeypatch.setattr(experiments, 'load_cpu_tokenizer', lambda path: (FixtureTokenizer(), lock))
    stage = tmp_path / 'dpo-stage'
    receipt = MODULE.stage_run(root, pilot, stage, tokenizer)
    return {'root': root, 'pilot': pilot, 'stage': stage, 'receipt': receipt, 'data': data,
            'tokenizer': tokenizer, 'tmp': tmp_path}


def decisions_for(staged, *, decision='prefer'):
    rows = read_jsonl(staged['pilot'] / 'packet/decisions_template.jsonl')
    items = {row['item_id']: row for row in read_jsonl(staged['pilot'] / 'packet/blinded.jsonl')}
    for number, row in enumerate(rows):
        row.update(annotation_id=f'explicit-fixture-{number}', reviewer_id='fixture-reviewer',
                   reviewed_at='2026-11-23T10:00:00-05:00', decision=decision,
                   rationale='Explicit fixture assertion, not a genuine project annotation.')
        if decision == 'prefer':
            chosen = deepcopy(items[row['item_id']]['candidates'][0]['response'])
            chosen['explanation'] = 'Different uncertainty explanation asserted only by this fixture.'
            row.update(chosen_response=chosen, chosen_candidate_id=None,
                       rejected_candidate_id='C1', rejected_response=None)
    path = staged['tmp'] / ('fixture-' + decision + '.jsonl')
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    return path


def finalize(staged, decisions=None, output_name='dpo-pilot-20261123-r99'):
    return MODULE.finalize_run(staged['stage'], staged['pilot'],
                               [decisions or decisions_for(staged)], staged['tmp'] / output_name)


def test_stage_freezes_exact_dirty_source_and_only_original_dev(staged):
    receipt, stage = staged['receipt'], staged['stage']
    assert receipt['status'] == 'awaiting_reviews' and receipt['training_executed'] is False
    assert (stage / 'source/scripts/new_fixture.py').read_text() == '# new fixture\n'
    source = json.loads((stage / 'source.json').read_text())
    assert source['working_tree_status'] and source['snapshot_kind'] == 'exact_working_tree_files_v1'
    assert (stage / 'source/scripts/execute_dpo_pilot.py').read_text() == '# modified fixture\n'
    assert not (stage / 'inputs/reviewed-data').exists()
    cohort = json.loads((stage / 'inputs/cohort.json').read_text())
    bt_files = list((stage / 'inputs/evaluation').rglob('*.json'))
    assert len(bt_files) == cohort['counts']['dev'] == 1
    assert all(row['split'] in ('train', 'dev') for row in cohort['pairs'])
    assert MODULE.verify_staging(stage, staged['pilot']) == receipt
    with pytest.raises(ValueError, match='absent'):
        MODULE.stage_run(staged['root'], staged['pilot'], stage, staged['tokenizer'])
    # A staged pending artifact must fail before an executor can touch CUDA.
    with pytest.raises((ValueError, FileNotFoundError)):
        MODULE.verify_payload(stage)


@pytest.mark.parametrize('part', ['staged', 'source', 'source_added', 'source_removed', 'tokenizer', 'original_bt'])
def test_staged_or_original_drift_is_refused(staged, part):
    if part == 'staged':
        path = staged['stage'] / 'inputs/cohort.json'
    elif part == 'source':
        path = staged['root'] / 'scripts/execute_dpo_pilot.py'
    elif part == 'source_added':
        path = staged['root'] / 'scripts/added_later.py'
    elif part == 'source_removed':
        (staged['root'] / 'scripts/new_fixture.py').unlink()
        path = None
    elif part == 'tokenizer':
        path = staged['tokenizer'] / 'tokenizer.json'
    else:
        key = read_jsonl(staged['pilot'] / 'packet/private_key.jsonl')[0]
        path = Path(key['bt']['path'])
    if path:
        path.write_text(path.read_text() + '\n' if path.exists() else '# new source\n')
    with pytest.raises(ValueError, match='changed|regular'):
        MODULE.verify_staging(staged['stage'], staged['pilot'])


def test_real_import_format_exact_tokens_and_independent_portable_archive(staged):
    report = finalize(staged)
    assert report['status'] == 'verified_fresh_extraction'
    assert report['training_executed'] is False and report['qualified_for_project_training'] is False
    output = Path(report['output_dir'])
    payload = output / output.name
    assert MODULE.verify_payload(payload)['rows'] == {'train': 1, 'dev': 1}
    audit = json.loads((payload / 'token-audit.json').read_text())
    assert audit['reviewed_sequences_audited'] is True and audit['truncation'] is False
    assert len(audit['token_lengths']) == 2
    assert all(row['chosen_total_tokens'] <= 49152 for row in audit['token_lengths'])
    plan = json.loads((payload / 'plan.json').read_text())
    assert plan['status'] == 'ready_for_reviewed_dpo_pilot' and plan['reviewed_counts'] == {'train': 1, 'dev': 1}
    assert (payload / 'reviews/submitted/decisions-001.jsonl').read_bytes() == decisions_for(staged).read_bytes()
    assert MODULE.verify_transfer(Path(report['archive_path']), output.name)['rows'] == {'train': 1, 'dev': 1}
    # Portable verification cannot depend on original machine paths remaining.
    staged['data']['manifest_path'].unlink()
    assert MODULE.verify_payload(payload)['training_executed'] is False


def test_runtime_results_are_allowed_but_extra_immutable_inputs_are_refused(staged):
    report = finalize(staged)
    output = Path(report['output_dir'])
    payload = output / output.name
    results = payload / 'results/logs'
    results.mkdir(parents=True)
    (results / 'fixture.log').write_text('Explicit fixture runtime log only.')
    assert MODULE.verify_payload(payload, require_reviews=True)['rows'] == {'train': 1, 'dev': 1}
    (payload / 'inputs/extra.json').write_text('{}')
    with pytest.raises(ValueError, match='file set or checksums'):
        MODULE.verify_payload(payload)


@pytest.mark.parametrize('problem', ['test', 'unknown', 'condition', 'duplicate'])
def test_original_split_and_cohort_checks_cannot_be_evaded_by_rehashing(staged, problem):
    """Even internally consistent hashes cannot reassign original train data."""
    pilot = staged['pilot']
    cohort_path = pilot / 'cohort.json'
    cohort = json.loads(cohort_path.read_text())
    if problem == 'test':
        cohort['pairs'][0]['split'] = 'test'
    elif problem == 'unknown':
        cohort['pairs'][0]['pair_id'] = 'unknown-original-pair'
    elif problem == 'condition':
        cohort['pairs'][0]['initial_condition_id'] = 'another-original-group'
    else:
        cohort['pairs'].append(deepcopy(cohort['pairs'][0]))
    cohort_path.write_text(json.dumps(cohort))
    packet_path = pilot / 'packet/packet_manifest.json'
    packet = json.loads(packet_path.read_text())
    packet['sources'] = [fingerprint(cohort_path) if source['path'] == str(cohort_path) else source
                         for source in packet['sources']]
    packet['fitting_cohort'] = fingerprint(cohort_path)
    packet_path.write_text(json.dumps(packet))
    prep_path = pilot / 'preparation.json'
    prep = json.loads(prep_path.read_text())
    prep['artifacts']['cohort.json'] = fingerprint(cohort_path)
    prep['artifacts']['packet/packet_manifest.json'] = fingerprint(packet_path)
    prep_path.write_text(json.dumps(prep))
    with pytest.raises(ValueError, match='duplicate, test, unknown or reassigned'):
        MODULE._pilot(pilot)


def test_symlinks_and_unsafe_checksum_paths_are_refused(staged):
    path = staged['root'] / 'scripts/new_fixture.py'
    path.unlink()
    path.symlink_to(staged['root'] / 'scripts/execute_dpo_pilot.py')
    with pytest.raises(ValueError, match='regular|symlink'):
        MODULE.verify_staging(staged['stage'], staged['pilot'])
    for unsafe in ('../outside', '/absolute', 'with\\backslash', 'a/../outside', 'a//b'):
        with pytest.raises(ValueError, match='unsafe'):
            MODULE._relative(unsafe)


@pytest.mark.parametrize('decision', ['tie', 'skip', 'disputed'])
def test_no_order_or_unresolved_reviews_cannot_publish_training(staged, decision):
    output = staged['tmp'] / 'dpo-pilot-20261123-r99'
    with pytest.raises(ValueError, match='incomplete|ordered'):
        finalize(staged, decisions_for(staged, decision=decision))
    assert not output.exists()


@pytest.mark.parametrize('problem', ['blank', 'partial', 'duplicate', 'stale', 'identical', 'oversized'])
def test_invalid_or_nonhuman_template_decisions_never_publish(staged, problem):
    if problem == 'blank':
        path = staged['pilot'] / 'packet/decisions_template.jsonl'
    else:
        path = decisions_for(staged)
        rows = read_jsonl(path)
        if problem == 'partial':
            rows.pop()
        elif problem == 'duplicate':
            rows.append(deepcopy(rows[0]))
        elif problem == 'stale':
            rows[0]['prompt_sha256'] = 'f' * 64
        elif problem == 'identical':
            item = read_jsonl(staged['pilot'] / 'packet/blinded.jsonl')[0]
            rows[0]['chosen_response'] = item['candidates'][0]['response']
        else:
            rows[0]['chosen_response']['explanation'] = 'x' * 513
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    with pytest.raises(ValueError):
        finalize(staged, path)
    assert not (staged['tmp'] / 'dpo-pilot-20261123-r99').exists()


def test_cpu_exact_token_limit_refuses_long_correction(staged, monkeypatch):
    original = FixtureTokenizer.__call__
    def too_long(self, text, **kwargs):
        values = original(self, text, **kwargs)['input_ids']
        # Preserve a truthful prefix/EOS while simulating a complete sequence
        # above this pilot's qualified ceiling; the publisher must not truncate.
        if text.endswith('\x03'):
            values = values[:-1] + [100] * 49152 + [3]
        return {'input_ids': values}
    monkeypatch.setattr(FixtureTokenizer, '__call__', too_long)
    with pytest.raises(ValueError, match='no truncation'):
        finalize(staged)
    assert not (staged['tmp'] / 'dpo-pilot-20261123-r99').exists()


@pytest.mark.parametrize('problem', ['changed', 'extra', 'duplicate', 'traversal', 'symlink', 'absolute', 'results'])
def test_archive_corruption_and_unsafe_file_inventory_are_refused(staged, problem):
    report = finalize(staged)
    corrupted = staged['tmp'] / 'corrupted.tar.gz'
    output_name = Path(report['output_dir']).name
    with tarfile.open(report['archive_path'], 'r:gz') as source, tarfile.open(corrupted, 'w:gz') as destination:
        members = source.getmembers()
        for member in members:
            raw = source.extractfile(member).read()
            if problem == 'changed' and member.name.endswith('/source/scripts/new_fixture.py'):
                raw += b'# changed\n'
                member.size = len(raw)
            destination.addfile(member, io.BytesIO(raw))
        if problem != 'changed':
            names = {'extra': output_name + '/extra', 'duplicate': members[0].name,
                     'traversal': output_name + '/../escape', 'symlink': output_name + '/link',
                     'absolute': '/absolute/escape', 'results': output_name + '/results/not-an-input.log'}
            member = tarfile.TarInfo(names[problem])
            if problem == 'symlink':
                member.type, member.linkname = tarfile.SYMTYPE, '/etc/passwd'
                destination.addfile(member)
            else:
                member.size = 3
                destination.addfile(member, io.BytesIO(b'bad'))
    with pytest.raises(ValueError):
        MODULE.verify_transfer(corrupted, output_name)
