"""Actual browser corrections round-trip through provenance and DPO formatting.

All supplied decisions in these tests are explicit fixtures, never project
annotations or evidence of real reviewer behavior.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

from test_review_candidates import candidate_sources, training_case  # noqa: F401
from telemetry_reasoning.eval.review import read_jsonl
from telemetry_reasoning.models.preference_review import export_preference_packet, import_preference_decisions
from telemetry_reasoning.models.review_candidates import prepare_candidates
from telemetry_reasoning.models.training_data import prepare_training_data

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from prepare_correction_pilot import select_pilot  # noqa: E402
from render_review_ui import render_review_ui  # noqa: E402


def correction_packet(data, tmp_path):
    prepared = tmp_path / 'prepared'
    prepare_candidates(data['index_path'], data['cohort_path'], data['manifest_path'], data['root'],
                       prepared, review_mode='correction')
    packet = tmp_path / 'correction-packet'
    receipt = export_preference_packet(data['root'], prepared / 'candidates.jsonl', data['manifest_path'], packet,
        scope='Explicit synthetic fixture assertions only.', cohort=data['cohort_path'],
        prompt_serialization='telemetry_columnar_v1', review_mode='correction', include_reference_labels=True)
    return packet, prepared, receipt


def test_correction_packet_has_only_real_source_and_no_automatic_ordering(candidate_sources, tmp_path):
    packet, prepared, receipt = correction_packet(candidate_sources, tmp_path)
    assert receipt['review_mode'] == 'correction'
    for row in read_jsonl(prepared / 'candidates.jsonl'):
        assert len(row['candidates']) == 1
        assert row['candidates'][0]['source']['kind'] == 'model_output'
    for row in read_jsonl(packet / 'blinded.jsonl'):
        assert row['review_mode'] == 'correction' and len(row['candidates']) == 1
        assert 'reference_failure_mode' in row
        assert all('reference_failure_mode' not in message['content'] for message in row['messages'])
    with pytest.raises(ValueError):
        import_preference_decisions(packet, [packet / 'decisions_template.jsonl'], tmp_path / 'blank')
    assert not (tmp_path / 'blank/reviewed.jsonl').exists()


def test_review_guidance_is_visible_escaped_and_does_not_change_packet(candidate_sources, tmp_path):
    packet, _, _ = correction_packet(candidate_sources, tmp_path)
    original = {p.name: p.read_bytes() for p in packet.iterdir() if p.is_file()}
    instructions = 'Prefer supported explanations. <script>alert("fixture")</script>'
    ui = tmp_path / 'guided-ui'
    result = render_review_ui(packet_dir=packet, output_dir=ui, instructions=instructions)
    assert result['instructions_sha256'] == hashlib.sha256(instructions.encode()).hexdigest()
    assert '&lt;script&gt;' in (ui / 'workbook.html').read_text()
    assert instructions not in (ui / 'workbook.html').read_text()
    assert (ui / 'workbook.md').read_text().startswith(instructions)
    assert original == {p.name: p.read_bytes() for p in packet.iterdir() if p.is_file()}
    for invalid in ('  ', 5):
        with pytest.raises(ValueError, match='instructions must be nonempty text'):
            render_review_ui(packet_dir=packet, output_dir=tmp_path / 'invalid-ui', instructions=invalid)
        assert not (tmp_path / 'invalid-ui').exists()


def node_script(packet, tmp_path, body):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node required for actual generated workbook JavaScript')
    render_review_ui(packet_dir=packet, output_dir=tmp_path / 'ui')
    page = (tmp_path / 'ui/workbook.html').read_text()
    script = re.search(r'<script>(.*?)</script>', page, re.S).group(1)
    harness = '''
const downloads = [], alerts = [], nodes = {};
globalThis.alert = message => alerts.push(message);
globalThis.localStorage = {getItem: () => null, setItem: () => {}};
globalThis.Blob = class {constructor(parts) {this.text = parts.join('');}};
globalThis.URL = {createObjectURL: blob => blob.text};
globalThis.document = {
  getElementById: id => nodes[id] ||= {value: id === 'reviewerId' ? 'fixture-reviewer' : '', textContent: '', innerHTML: ''},
  querySelectorAll: () => [],
  createElement: () => ({click() {downloads.push(this.href);}})
};
''' + script + body
    path = tmp_path / 'browser-test.js'
    path.write_text(harness)
    result = subprocess.run([node, str(path)], text=True, capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_browser_authored_corrections_import_and_format_without_prompt_changes(candidate_sources, tmp_path):
    packet, _, _ = correction_packet(candidate_sources, tmp_path)
    rows = node_script(packet, tmp_path, '''
for (const it of ITEMS) {
  const payload = JSON.parse(it.raw_payload_pretty);
  const stage = payload.subtasks.find(s => s.failure_samples.length);
  const sample = stage.failure_samples[0];
  const response = {...it.candidates[0].response, status:'ok', predicted_failure_mode:'position_error',
    predicted_subtask:stage.subtask, explanation:'Fixture-only human correction on supplied observations.',
    evidence:[{subtask:stage.subtask,timestamp:sample.timestamp,feature:'ee_pos',value:sample.ee_pos}]};
  document.getElementById(it.item_id + '_chosen_selection').value = 'correction';
  document.getElementById(it.item_id + '_rejected_selection').value = 'C1';
  document.getElementById(it.item_id + '_chosen_draft').value = JSON.stringify(response);
  applyCorrection(it.item_id);
  setRationale(it.item_id, 'Fixture assertion, not an actual project annotation.');
}
if (alerts.length) throw Error(alerts.join());
downloadJsonl();
console.log(JSON.stringify(downloads[0].trim().split('\\n').map(JSON.parse)));
''')
    assert len(rows) == 2 and all(row['chosen_candidate_id'] is None and row['rejected_candidate_id'] == 'C1' for row in rows)
    path = tmp_path / 'fixture-decisions.jsonl'
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    imported = tmp_path / 'imported'
    result = import_preference_decisions(packet, [path], imported)
    assert result['training_acceptance'] == 'reviewed_annotations_supplied'
    formatted = tmp_path / 'formatted'
    report = prepare_training_data(candidate_sources['root'], imported / 'reviewed.jsonl',
        candidate_sources['manifest_path'], formatted, prompt_serialization='telemetry_columnar_v1',
        response_serialization='observed_json_v2')
    assert report['rows'] == {'train': 1, 'dev': 1}
    original = {row['task']: row['messages'] for row in read_jsonl(packet / 'blinded.jsonl')}
    for split in ('train', 'dev'):
        # Formatter keeps references and decisions in provenance, outside messages.
        for row in read_jsonl(formatted / 'dpo' / f'{split}.jsonl'):
            assert row['prompt'] in original.values()
            assert 'reference_failure_mode' not in json.dumps(row['prompt'])


def test_browser_rejects_invalid_identical_and_stale_corrections(candidate_sources, tmp_path):
    packet, _, _ = correction_packet(candidate_sources, tmp_path)
    result = node_script(packet, tmp_path, '''
const it = ITEMS[0], id = it.item_id, original = it.candidates[0].response;
const choose = document.getElementById(id + '_chosen_selection'); choose.value = 'correction';
document.getElementById(id + '_rejected_selection').value = 'C1';
const draft = document.getElementById(id + '_chosen_draft');
const invalid = [JSON.stringify(original), '{bad', JSON.stringify({...original, explanation:'x'.repeat(513)}),
  JSON.stringify({...original, evidence:[{subtask:'grasp',timestamp:999,feature:'gripper_force',value:999}]}),
  JSON.stringify({...original, explanation:'changed'}).replace('"explanation":', '"explanation":"duplicate","explanation":')];
for (const text of invalid) {
  draft.value = text; applyCorrection(id);
  if (state[id].decision) throw Error('Invalid correction acquired a decision');
}
draft.value = JSON.stringify({...original, explanation:'Different supported fixture uncertainty.'});
applyCorrection(id);
setRationale(id, 'Fixture rationale.');
if (!state[id].correction_applied) throw Error('Valid correction failed');
setCorrectionDraft(id, 'chosen', draft.value + ' ');
downloadJsonl(true);
if (downloads.length) throw Error('Unapplied modified draft exported an old decision');
applyCorrection(id);
setDecision(id, 'skip', null, null);
downloadJsonl(true);
const row = JSON.parse(downloads[0]);
if (row.chosen_response || row.rejected_response || row.chosen_candidate_id || row.rejected_candidate_id) throw Error('Skip retained stale ordering');
console.log(JSON.stringify({invalid: invalid.length, decision: row.decision}));
''')
    assert result == {'invalid': 5, 'decision': 'skip'}


@pytest.mark.parametrize('mutation', ['overlong', 'abstention_citations'])
def test_importer_enforces_wire_protocol_for_corrected_responses(candidate_sources, tmp_path, mutation):
    packet, _, _ = correction_packet(candidate_sources, tmp_path)
    items = {r['item_id']: r for r in read_jsonl(packet / 'blinded.jsonl')}
    rows = read_jsonl(packet / 'decisions_template.jsonl')
    for row in rows:
        value = deepcopy(items[row['item_id']]['candidates'][0]['response'])
        value['explanation'] = 'x' * 513 if mutation == 'overlong' else 'Fixture corrected uncertainty.'
        if mutation == 'abstention_citations':
            # This case uses observed citation bytes recovered from the fixture tree.
            tree = candidate_sources['trees'][items[row['item_id']]['task']]
            from telemetry_reasoning.models.prompts import build_prompt
            prompt = build_prompt(tree, 'main', serialization='telemetry_columnar_v1')
            stage = next(s for s in prompt.payload['subtasks'] if s['failure_samples'])
            sample = stage['failure_samples'][0]
            value['evidence'] = [{'subtask': stage['subtask'], 'timestamp': sample['timestamp'],
                                  'feature': 'gripper_force', 'value': sample['gripper_force']}]
        row.update(annotation_id='fixture-' + row['item_id'], reviewer_id='fixture',
            reviewed_at='2026-11-22T12:00:00-05:00', rationale='Fixture assertion only.', decision='prefer',
            chosen_response=value, rejected_candidate_id='C1')
    path = tmp_path / 'fixture-invalid.jsonl'
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    with pytest.raises(ValueError):
        import_preference_decisions(packet, [path], tmp_path / 'invalid')
    assert not (tmp_path / 'invalid/reviewed.jsonl').exists()


def test_small_cohort_keeps_original_splits_and_refuses_unbalanced_budget(candidate_sources, tmp_path):
    data = candidate_sources
    manifest = json.loads(data['manifest_path'].read_text())
    manifest['release_status'] = 'certified'
    data['manifest_path'].write_text(json.dumps(manifest))
    cohort = json.loads(data['cohort_path'].read_text())
    from telemetry_reasoning.eval.review import fingerprint
    cohort['dataset_manifest_sha256'] = fingerprint(data['manifest_path'])['sha256']
    data['cohort_path'].write_text(json.dumps(cohort))
    index = json.loads(data['index_path'].read_text())
    index['source_cohort'] = {k: fingerprint(data['cohort_path'])[k] for k in ('sha256', 'size_bytes')}
    data['index_path'].write_text(json.dumps(index))
    # Fixture has only one task in each split. It must refuse rather than
    # silently making a pilot with no pickup/transport train/dev comparison.
    with pytest.raises(ValueError, match='insufficient fitting'):
        select_pilot(data['cohort_path'], data['index_path'], data['manifest_path'], train_per_task=1, dev_per_task=1)
    cohort['pairs'][0]['split'] = 'test'
    data['cohort_path'].write_text(json.dumps(cohort))
    with pytest.raises(ValueError):
        select_pilot(data['cohort_path'], data['index_path'], data['manifest_path'], train_per_task=1, dev_per_task=1)


def test_selector_is_balanced_deterministic_and_reports_partial_groups(tmp_path, monkeypatch):
    import prepare_correction_pilot as pilot_module
    from telemetry_reasoning.eval.review import fingerprint
    index, rows, sources = {}, [], []
    for task in ('pick_up_object', 'transport_object'):
        for split in ('train', 'dev'):
            for i in range(6):
                pair = split + str(i)
                group = split + str(i % 2)
                index[task, pair] = {'split': split, 'initial_condition_id': group, 'failure_mode': 'mode' + str(i % 4)}
                row = {'task': task, 'pair_id': pair, 'split': split, 'initial_condition_id': group,
                       'input_tokens': 24000 + i * 100, 'prompt_sha256': f'{i:064x}'}
                rows.append(row)
                sources.append({**row, 'status': 'ok' if i % 2 else 'abstain'})
    monkeypatch.setattr(pilot_module, '_split_index', lambda _: index)
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'release_status': 'certified'}))
    cohort = tmp_path / 'cohort.json'
    cohort.write_text(json.dumps({'kind': 'prospective_preference_cohort', 'synthetic': False,
        'test_data_used': False, 'dataset_manifest_sha256': fingerprint(manifest)['sha256'],
        'pairs': rows, 'counts': {'train': 12, 'dev': 12}}))
    source_index = tmp_path / 'sources.json'
    source_index.write_text(json.dumps({'status': 'verified_actual_model_candidate_sources',
        'source_cohort': {k: fingerprint(cohort)[k] for k in ('sha256', 'size_bytes')},
        'count': 24, 'counts_by_split': {'train': 12, 'dev': 12}, 'records': sources}))
    selected, actual = select_pilot(cohort, source_index, manifest)
    assert selected['counts'] == {'train': 8, 'dev': 4}
    assert len(actual) == 12 and all(not g['complete'] for g in selected['groups'])
    assert select_pilot(cohort, source_index, manifest)[0] == selected
    for task in ('pick_up_object', 'transport_object'):
        chosen = [r for r in selected['pairs'] if r['task'] == task and r['split'] == 'train']
        assert len(chosen) == 4 and len({index[task, r['pair_id']]['failure_mode'] for r in chosen}) == 4
    with pytest.raises(ValueError, match='insufficient fitting'):
        select_pilot(cohort, source_index, manifest, context_tokens=10000)
