"""Complete-sequence qualification contracts; no fake can become GPU acceptance."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from telemetry_reasoning.models import training_qualification as qualification
from telemetry_reasoning.models.training_data import prepare_training_data
from test_training_data import case  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]


class Tokenizer:
    eos_token_id = 2
    chat_template = 'offline contract fixture'
    merge_boundary = False
    omit_eos = False

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize
        prompt = 'SYS ' + messages[0]['content'] + ' USER ' + messages[1]['content'] + ' ASSISTANT '
        return prompt if add_generation_prompt else prompt + messages[-1]['content'] + ('' if self.omit_eos else ' EOS')

    def __call__(self, text, *, add_special_tokens):
        ids = [2 if word == 'EOS' else sum(map(ord, word)) + 3 for word in text.split()]
        if self.merge_boundary and ('chosen' in text or 'rejected' in text):
            ids[0] += 1
        return {'input_ids': ids}


@pytest.fixture
def rows():
    record = {'prompt': [{'role': 'system', 'content': 'rules'}, {'role': 'user', 'content': 'observations'}],
              'chosen': [{'role': 'assistant', 'content': 'chosen rationale'}],
              'rejected': [{'role': 'assistant', 'content': 'rejected rationale'}]}
    return {'train': [deepcopy(record)], 'dev': [deepcopy(record)]}


class Tensor:
    def __init__(self, value):
        self.value = value
    def tolist(self):
        return self.value


def collator(examples):
    record = examples[0]
    complete = [record['prompt_ids'] + record[f'{name}_ids'] for name in ('chosen', 'rejected')]
    width = max(map(len, complete))
    return {name: Tensor(values) for name, values in {
        'input_ids': [r + [0] * (width - len(r)) for r in complete],
        'attention_mask': [[1] * len(r) + [0] * (width - len(r)) for r in complete],
        'completion_mask': [[0] * len(record['prompt_ids']) + [1] * len(record[f'{name}_ids']) +
                            [0] * (width - len(record['prompt_ids']) - len(record[f'{name}_ids']))
                            for name in ('chosen', 'rejected')],
    }.items()}


def test_complete_conversation_tokens_include_one_eos_and_actual_masks(rows):
    sequences, lengths = qualification.audit_complete_sequences(rows, Tokenizer(), 100)
    assert len(lengths) == 2
    for records in sequences.values():
        assert records[0]['chosen_ids'][-1] == 2
        assert records[0]['chosen_ids'].count(2) == 1
    audited = qualification.audit_processed_sequences(sequences, sequences, collator)
    assert len(audited) == 2


@pytest.mark.parametrize('problem', ['boundary', 'eos', 'oversize', 'same_alternatives'])
def test_full_sequence_audit_rejects_boundary_eos_context_and_identical_ids(rows, problem):
    tokenizer = Tokenizer()
    tokenizer.merge_boundary = problem == 'boundary'
    tokenizer.omit_eos = problem == 'eos'
    if problem == 'same_alternatives':
        rows['train'][0]['rejected'] = rows['train'][0]['chosen']
    with pytest.raises(ValueError):
        qualification.audit_complete_sequences(rows, tokenizer, 3 if problem == 'oversize' else 100)


@pytest.mark.parametrize('problem', ['rows', 'ids', 'attention', 'loss_mask'])
def test_processed_ids_and_actual_collator_masks_cannot_change(rows, problem):
    sequences, _ = qualification.audit_complete_sequences(rows, Tokenizer(), 100)
    actual = deepcopy(sequences)
    if problem == 'rows':
        actual['train'] = []
    if problem == 'ids':
        actual['train'][0]['chosen_ids'] = actual['train'][0]['chosen_ids'][:-1]
    def altered(examples):
        batch = collator(examples)
        if problem in ('attention', 'loss_mask'):
            name = 'attention_mask' if problem == 'attention' else 'completion_mask'
            batch[name].value[0][0] = 1 - batch[name].value[0][0]
        return batch
    with pytest.raises(ValueError):
        qualification.audit_processed_sequences(sequences, actual, altered)


def test_synthetic_export_cannot_reach_qualification_runtime(case, monkeypatch, tmp_path):
    prepare_training_data(case['root'], case['prefs'], case['manifest_path'], case['output'], synthetic_demo=True)
    monkeypatch.setattr(qualification, '_runtime', lambda **kw: pytest.fail('runtime reached synthetic project data'))
    with pytest.raises(ValueError, match='synthetic_demo_only'):
        qualification.qualify_training(case['output'], ROOT / 'configs/training-qualification-v1.yaml',
                                       'main', tmp_path / 'output')


def test_synthetic_qualification_receipt_cannot_admit_project_training(tmp_path):
    path = tmp_path / 'training_qualification.json'
    path.write_text(json.dumps({'status': 'completed', 'synthetic': True,
                                'optimizer_acceptance': 'synthetic_api_smoke_only',
                                'qualified_for_project_training': False}))
    with pytest.raises(ValueError, match='not genuine'):
        qualification.verify_qualification(path, config_path=tmp_path / 'missing', data_dir=tmp_path, variant='main')


def test_runtime_drift_refuses_before_torch_import(monkeypatch):
    monkeypatch.setattr(qualification.metadata, 'version', lambda name: '0.0.0')
    with pytest.raises(ValueError, match='requires torch'):
        qualification._runtime(tiny=True)


@pytest.mark.parametrize('current', [None, {'backend': 'cudaMallocAsync', 'environment': {}}])
def test_reviewed_qualification_cannot_follow_changed_allocator(tmp_path, current):
    recorded = dict(device='cuda', dtype='bfloat16', quantization='none', cuda_build='13.0',
        cuda_name='fixture', cuda_capability=[12, 0], cuda_total_bytes=32,
        package_versions=qualification.PINS, sdk_implementation_sha256={},
        allocator={'backend': 'native', 'environment': {'PYTORCH_ALLOC_CONF': 'expandable_segments:True'}})
    runtime = deepcopy(recorded)
    if current is None:
        runtime.pop('allocator')
    else:
        runtime['allocator'] = current
    report = dict(status='completed', synthetic=False, qualified_for_project_training=True,
        training_acceptance='reviewed_annotations_supplied', optimizer_acceptance='measured_reviewed_cuda_probe',
        profile_id=qualification.PROFILE, qualification_scope='reviewed_export_cuda_optimizer_probe',
        model_variant='main', runtime=recorded)
    path = tmp_path / 'fixture-only.json'
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='allocator'):
        qualification.verify_qualification(path, config_path=ROOT / 'configs/training-qualification-v1.yaml',
                                          data_dir=tmp_path, variant='main', runtime=runtime)


def test_qualifier_help_has_no_heavy_runtime_imports():
    source = '''import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in {'torch','trl','peft','datasets','transformers'}:
            raise AssertionError('heavy import')
sys.meta_path.insert(0,Block());sys.argv=['qualify_training','--help']
runpy.run_path('scripts/qualify_training.py',run_name='__main__')'''
    result = subprocess.run([sys.executable, '-c', source], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(os.environ.get('TRAINING_TINY_NATIVE') != '1', reason='separate pinned tiny DPO environment opt-in')
def test_actual_tiny_cpu_dpo_optimizer_reference_masks_and_adapter_reload(tmp_path):
    report = qualification.tiny_cpu_smoke(tmp_path / 'smoke')
    assert report['synthetic'] is True and report['qualified_for_project_training'] is False
    assert report['optimizer_acceptance'] == 'synthetic_api_smoke_only'
    measurements = report['measurements']
    assert measurements['optimizer_steps'] >= 1
    assert measurements['changed_trainable_parameters']
    assert measurements['frozen_base_unchanged']
    assert measurements['activation_checkpointing_enabled_for_backward']
    assert measurements['optimizer_state_reloaded']
    assert measurements['adapter_save_reload_inference_matched']
    assert measurements['all_train_dev_rows_token_and_mask_audited'] == 4
    assert all(norm > 0 for norm in measurements['gradient_norms'])
    with pytest.raises(ValueError, match='not genuine'):
        qualification.verify_qualification(tmp_path / 'smoke/training_qualification.json',
                                           config_path=ROOT / 'configs/training-qualification-v1.yaml',
                                           data_dir=tmp_path, variant='main')


def test_wrong_device_receipt_cannot_admit_training(tmp_path):
    report = dict(status='completed', synthetic=False, qualified_for_project_training=True,
                  training_acceptance='reviewed_annotations_supplied', optimizer_acceptance='measured_reviewed_cuda_probe',
                  profile_id=qualification.PROFILE, qualification_scope='reviewed_export_cuda_optimizer_probe',
                  model_variant='main', runtime={'device': 'cuda'})
    path = tmp_path / 'unit-fixture-receipt.json'
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='runtime drift'):
        qualification.verify_qualification(path, config_path=tmp_path / 'unused', data_dir=tmp_path,
                                           variant='main', runtime={'device': 'cpu'})


def test_failed_operations_are_retained_without_optimizer_acceptance(tmp_path, rows, monkeypatch):
    config = qualification.TrainingConfig(profile=qualification.PROFILE)
    sequences, _ = qualification.audit_complete_sequences(rows, Tokenizer(), 100)
    monkeypatch.setattr(qualification, '_run_operations', lambda *args: (_ for _ in ()).throw(RuntimeError('save failed')))
    output = tmp_path / 'failed'
    report = {'synthetic': True, 'qualification_scope': 'unit_fixture_only'}
    with pytest.raises(RuntimeError, match='save failed'):
        qualification._execute(output, report, lambda: None, Tokenizer(), sequences, rows, config, None, {})
    receipt = json.loads((output / 'training_qualification.json').read_text())
    assert receipt['status'] == 'failed' and receipt['qualified_for_project_training'] is False
    assert receipt['optimizer_acceptance'] == 'not_accepted'
    with pytest.raises(FileExistsError):
        qualification._execute(output, report, lambda: None, Tokenizer(), sequences, rows, config, None, {})


@pytest.mark.skipif(os.environ.get('TRAINING_TINY_NATIVE') != '1', reason='separate pinned tiny DPO environment opt-in')
def test_actual_corrupt_optimizer_checkpoint_retains_failed_receipt(tmp_path, monkeypatch):
    import torch
    monkeypatch.setattr(torch, 'save', lambda state, path: Path(path).write_bytes(b'corrupt optimizer checkpoint'))
    output = tmp_path / 'corrupt'
    with pytest.raises(Exception):
        qualification.tiny_cpu_smoke(output)
    report = json.loads((output / 'training_qualification.json').read_text())
    assert report['status'] == 'failed' and report['qualified_for_project_training'] is False
    assert report['optimizer_acceptance'] == 'not_accepted'


@pytest.mark.parametrize('field,value', [
    ('optimizer_steps', 0), ('gradient_norms', [0.]), ('losses', [float('nan')]),
    ('optimizer_state_reloaded', False), ('all_train_dev_rows_token_and_mask_audited', 1),
])
def test_unit_fixture_cannot_claim_updates_or_hide_incomplete_masks(tmp_path, field, value):
    """Counterfeit GPU metadata is temporary test input, never published evidence."""
    config = ROOT / 'configs/training-qualification-v1.yaml'
    runtime = dict(device='cuda', dtype='bfloat16', quantization='none', cuda_build='13.0',
                   cuda_name='unit fixture only', cuda_capability=[12, 0], cuda_total_bytes=32,
                   package_versions=qualification.PINS, sdk_implementation_sha256={})
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'manifest.json').write_text('{}')
    measurements = dict(adapter_save_reload_inference_matched=True, frozen_base_unchanged=True,
                        optimizer_steps=1, changed_trainable_parameters=['unit_fixture'],
                        optimizer_state_reloaded=True, activation_checkpointing_enabled_for_backward=True,
                        frozen_reference_checks=[{'unit_fixture': True}], all_train_dev_rows_token_and_mask_audited=2,
                        losses=[.5], gradient_norms=[1.], dev_metrics={'eval_loss': .5})
    measurements[field] = value
    report = dict(status='completed', synthetic=False, qualified_for_project_training=True,
                  training_acceptance='reviewed_annotations_supplied', optimizer_acceptance='measured_reviewed_cuda_probe',
                  profile_id=qualification.PROFILE, qualification_scope='reviewed_export_cuda_optimizer_probe',
                  model_variant='main', runtime=runtime, configuration=qualification.load_training_config(config).model_dump(mode='json'),
                  implementation_sha256=qualification._implementation(), config_sha256=qualification._hash(config.read_bytes()),
                  input_sha256={'manifest.json': qualification._hash((data / 'manifest.json').read_bytes())},
                  artifacts={}, rows={'train': 1, 'dev': 1}, measurements=measurements)
    path = tmp_path / 'unit-fixture-receipt.json'
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        qualification.verify_qualification(path, config_path=config, data_dir=data, variant='main', runtime=runtime)
