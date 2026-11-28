"""Synthetic capacity planning must retain failures and never admit training."""
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from telemetry_reasoning.models import training_qualification as qual

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/training-qualification-qlora-v1.yaml'


class Cuda:
    synchronize = staticmethod(lambda: None)
    reset_peak_memory_stats = staticmethod(lambda: None)
    max_memory_allocated = staticmethod(lambda: 100)
    max_memory_reserved = staticmethod(lambda: 200)
    mem_get_info = staticmethod(lambda: (900, 1000))
    memory_stats = staticmethod(lambda: {'num_alloc_retries': 0, 'num_ooms': 0})


def fake_runtime(monkeypatch):
    torch = SimpleNamespace(cuda=Cuda(), bfloat16='bfloat16')
    monkeypatch.setattr(qual, '_runtime', lambda **kwargs: (torch, {'cuda_device': 0}))
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *a, **k: object()),
        BitsAndBytesConfig=lambda **kw: kw, set_seed=lambda value: None))
    return torch


def test_capacity_runtime_failure_is_durable_without_training_acceptance(tmp_path, monkeypatch):
    monkeypatch.setattr(qual, '_runtime', lambda **kwargs: (_ for _ in ()).throw(ImportError('unit missing pin')))
    output = tmp_path / 'capacity'
    with pytest.raises(ImportError, match='unit missing pin'):
        qual.probe_memory_ceilings(output, CONFIG, [24576])
    report = json.loads((output / 'memory_ceiling_probe.json').read_text())
    assert report['status'] == 'failed' and report['synthetic'] is True
    assert report['qualified_for_project_training'] is False
    assert report['optimizer_acceptance'] == 'not_accepted'
    assert report['active_stage'] == 'runtime_validation'
    assert report['events'][-1]['status'] == 'failed'
    assert report['artifacts']['training_config.yaml']['sha256']
    with pytest.raises(ValueError, match='must be absent'):
        qual.probe_memory_ceilings(output, CONFIG, [24576])


def test_capacity_first_failed_stage_stops_ladder_and_preserves_completed_shape(tmp_path, monkeypatch):
    fake_runtime(monkeypatch)
    seen = []
    output = tmp_path / 'capacity'
    def runner(factory, seq, cfg, destination, torch, runtime, stage):
        total = len(seq['prompt_ids']) + len(seq['chosen_ids'])
        seen.append(total)
        with stage('unit_forward_backward'):
            current = json.loads((output / 'memory_ceiling_probe.json').read_text())
            assert current['active_stage'] == 'unit_forward_backward'
            assert current['events'][-1]['status'] == 'running'
            (destination / 'unit_evidence.json').write_text('{}')
            if total == 32768:
                raise RuntimeError('unit CUDA out of memory')
        return {'optimizer_steps': 1, 'parameter_update_verified': True}
    monkeypatch.setattr(qual, '_run_capacity_shape', runner)
    with pytest.raises(RuntimeError, match='unit CUDA out of memory'):
        qual.probe_memory_ceilings(output, CONFIG, [24576, 32768, 49152])
    report = json.loads((output / 'memory_ceiling_probe.json').read_text())
    assert seen == [24576, 32768]
    assert [r['status'] for r in report['probes']] == ['passed', 'failed']
    assert report['probes'][0]['operations']['optimizer_steps'] == 1
    assert report['probes'][1]['error_type'] == 'RuntimeError'
    assert report['failure']['message'] == 'unit CUDA out of memory'
    assert report['events'][-1]['status'] == 'failed'
    assert 'shape-24576/unit_evidence.json' in report['artifacts']
    assert 'shape-32768/unit_evidence.json' in report['artifacts']
    assert not (output / 'shape-49152').exists()
    assert report['qualified_for_project_training'] is False


@pytest.mark.parametrize('changes', [
    {'probe_lengths': [32768]}, {'completion_tokens': 1555}, {'synthetic': False},
    {'qualified_for_project_training': True}, {'schema_version': 2},
])
def test_capacity_plan_cannot_relabel_or_change_shapes(tmp_path, changes):
    plan = dict(schema_version=1, synthetic=True, qualified_for_project_training=False,
                probe_lengths=[24576], completion_tokens=512)
    plan.update(changes)
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match='bind exactly'):
        qual.probe_memory_ceilings(tmp_path / 'capacity', CONFIG, [24576], shape_plan=path)
    assert not (tmp_path / 'capacity').exists()


def test_capacity_success_is_synthetic_and_binds_unchanged_plan(tmp_path, monkeypatch):
    fake_runtime(monkeypatch)
    def runner(*args):
        with args[-1]('unit_save_reload'):
            pass
        return {'optimizer_steps': 1, 'adapter_save_reload_inference_matched': True}
    monkeypatch.setattr(qual, '_run_capacity_shape', runner)
    plan = dict(schema_version=1, synthetic=True, qualified_for_project_training=False,
                probe_lengths=[24576], completion_tokens=512, source_prompt_count=99)
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps(plan))
    output = tmp_path / 'capacity'
    report = qual.probe_memory_ceilings(output, CONFIG, [24576], shape_plan=path)
    assert report['status'] == 'completed'
    assert report['shape_plan_sha256'] == qual._hash(path.read_bytes())
    assert report['shape_plan'] == plan
    assert (output / 'shape_plan.json').read_bytes() == path.read_bytes()
    assert report['qualified_for_project_training'] is False
    assert report['optimizer_acceptance'] == 'synthetic_api_smoke_only'
    with pytest.raises(ValueError, match='not genuine'):
        qual.verify_qualification(output / 'memory_ceiling_probe.json', config_path=CONFIG, data_dir=tmp_path, variant='main')


def test_capacity_rejects_plan_changed_during_execution(tmp_path, monkeypatch):
    fake_runtime(monkeypatch)
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps(dict(schema_version=1, synthetic=True, qualified_for_project_training=False,
                                   probe_lengths=[24576], completion_tokens=512)))
    def runner(*args):
        path.write_text('{}')
        return {'optimizer_steps': 1}
    monkeypatch.setattr(qual, '_run_capacity_shape', runner)
    with pytest.raises(ValueError, match='changed during'):
        qual.probe_memory_ceilings(tmp_path / 'capacity', CONFIG, [24576], shape_plan=path)
    receipt = json.loads((tmp_path / 'capacity/memory_ceiling_probe.json').read_text())
    assert receipt['status'] == 'failed' and receipt['qualified_for_project_training'] is False


@pytest.mark.parametrize('lengths,budget', [([24576] * 2, 2700), ([32768, 24576], 2700),
                                         ([1024, 2048, 4096, 8192, 16384], 2700),
                                         ([24576], 2701), ([24576], 0), ([24576], True)])
def test_capacity_limits_refuse_before_runtime(tmp_path, monkeypatch, lengths, budget):
    monkeypatch.setattr(qual, '_runtime', lambda **kwargs: pytest.fail('runtime reached invalid budget'))
    with pytest.raises(ValueError):
        qual.probe_memory_ceilings(tmp_path / 'capacity', CONFIG, lengths, max_wall_seconds=budget)
    assert not (tmp_path / 'capacity').exists()


def test_capacity_time_limit_stops_before_another_stage(tmp_path, monkeypatch):
    fake_runtime(monkeypatch)
    ticks = [0.]
    monkeypatch.setattr(qual.time, 'monotonic', lambda: ticks[0])
    def runner(*args):
        with args[-1]('unit_reference'):
            ticks[0] = 2.
        with args[-1]('unit_backward'):
            pytest.fail('must stop at cooperative boundary')
    monkeypatch.setattr(qual, '_run_capacity_shape', runner)
    with pytest.raises(TimeoutError, match='wall limit'):
        qual.probe_memory_ceilings(tmp_path / 'capacity', CONFIG, [24576], max_wall_seconds=1)
    receipt = json.loads((tmp_path / 'capacity/memory_ceiling_probe.json').read_text())
    assert receipt['stopped_before_stage'] == 'unit_backward'
    assert receipt['status'] == 'failed'
    assert receipt['events'][-1]['status'] == 'passed'
    assert receipt['failure']['type'] == 'TimeoutError'


def test_capacity_optimizer_hash_covers_scalar_step_and_state_bytes():
    torch = pytest.importorskip('torch')
    state = {'state': {0: {'step': torch.tensor(1.), 'exp_avg': torch.tensor([.1, .2])}},
             'param_groups': [{'params': [0], 'lr': .000005}]}
    original = qual._capacity_state_hash(state, torch)
    assert original == qual._capacity_state_hash(deepcopy(state), torch)
    state['state'][0]['step'] += 1
    assert original != qual._capacity_state_hash(state, torch)


def test_allocator_retry_is_measured_and_failure_diagnostics_are_durable(tmp_path, monkeypatch):
    torch = fake_runtime(monkeypatch)
    monkeypatch.setenv('PYTORCH_ALLOC_CONF', 'expandable_segments:True')
    monkeypatch.delenv('PYTORCH_CUDA_ALLOC_CONF', raising=False)
    monkeypatch.delenv('PYTORCH_NO_CUDA_MEMORY_CACHING', raising=False)
    policy = {'schema_version': 1, 'backend': 'native', 'environment': {
        'PYTORCH_ALLOC_CONF': 'expandable_segments:True', 'PYTORCH_CUDA_ALLOC_CONF': None,
        'PYTORCH_NO_CUDA_MEMORY_CACHING': None}}
    monkeypatch.setattr(qual, '_runtime', lambda **kwargs: (torch, {'cuda_device': 0,
        'allocator': {'environment': policy['environment'], 'backend': 'native'}}))
    torch.cuda.memory_summary = lambda: 'fixture allocator summary'
    torch.cuda.memory_snapshot = lambda: [{'address': 123, 'blocks': []}]
    def runner(*args):
        with args[-1]('policy_forward_backward'):
            raise RuntimeError('original unit OOM')
    monkeypatch.setattr(qual, '_run_capacity_shape', runner)
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps(dict(schema_version=1, synthetic=True, qualified_for_project_training=False,
        probe_lengths=[24576], completion_tokens=512, allocator_policy=policy)))
    output = tmp_path / 'capacity'
    with pytest.raises(RuntimeError, match='original unit OOM'):
        qual.probe_memory_ceilings(output, CONFIG, [24576], shape_plan=plan)
    report = json.loads((output / 'memory_ceiling_probe.json').read_text())
    assert report['allocator_before_runtime']['environment'] == policy['environment']
    diagnostics = report['events'][-1]['failure_diagnostics']
    assert len(diagnostics['files']) == 3 and not diagnostics['errors']
    for name in diagnostics['files']:
        assert 'shape-24576/' + name in report['artifacts']
    assert (output / 'shape-24576/failure-memory-summary.txt').read_text() == 'fixture allocator summary'


def test_diagnostic_collection_errors_never_replace_original_failure(tmp_path):
    def failed():
        raise RuntimeError('unsupported unit diagnostic')
    torch = SimpleNamespace(cuda=SimpleNamespace(memory_stats=failed, memory_summary=failed, memory_snapshot=failed))
    report = qual._capacity_failure_diagnostics(torch, tmp_path)
    assert report['files'] == [] and len(report['errors']) == 3
    assert all(value['type'] == 'RuntimeError' for value in report['errors'].values())


@pytest.mark.parametrize('change', ['backend', 'alias', 'caching', 'requested'])
def test_retry_allocator_drift_refuses(change):
    policy = {'schema_version': 1, 'backend': 'native', 'environment': {
        'PYTORCH_ALLOC_CONF': 'expandable_segments:True', 'PYTORCH_CUDA_ALLOC_CONF': None,
        'PYTORCH_NO_CUDA_MEMORY_CACHING': None}}
    actual = deepcopy(policy)
    if change == 'backend': actual['backend'] = 'cudaMallocAsync'
    if change == 'alias': actual['environment']['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:64'
    if change == 'caching': actual['environment']['PYTORCH_NO_CUDA_MEMORY_CACHING'] = '1'
    if change == 'requested': actual['environment']['PYTORCH_ALLOC_CONF'] = None
    with pytest.raises(ValueError, match='differs'):
        qual._validate_allocator_policy(policy, actual)


def test_capacity_loaded_nf4_and_cuda_are_measured():
    quant = dict(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                 bnb_4bit_compute_dtype='bfloat16')
    base = SimpleNamespace(is_loaded_in_4bit=True, hf_device_map={'': 0},
                           config=SimpleNamespace(quantization_config=quant),
                           parameters=lambda: [SimpleNamespace(device=SimpleNamespace(type='cuda', index=0))])
    qual._capacity_validate_model(base)
    for change, match in [('fp4', 'quantization'), ('cpu', 'offload'), ('parameter', 'every model')]:
        copied = deepcopy(base)
        if change == 'fp4':
            copied.config.quantization_config['bnb_4bit_quant_type'] = 'fp4'
        elif change == 'cpu':
            copied.hf_device_map = {'': 'cpu'}
        else:
            copied.parameters = lambda: [SimpleNamespace(device=SimpleNamespace(type='cpu'))]
        with pytest.raises(ValueError, match=match):
            qual._capacity_validate_model(copied)


@pytest.mark.skipif(os.environ.get('TRAINING_TINY_NATIVE') != '1',
                    reason='separate pinned tiny training environment opt-in')
def test_capacity_shape_actual_tiny_cpu_optimizer_and_adapter_roundtrip(tmp_path, monkeypatch):
    """Exercise the whole operation lifecycle on random unquantized CPU weights.

    Device validation is explicitly replaced for this unit test. This cannot
    establish NF4/CUDA acceptance or create a qualification receipt.
    """
    from contextlib import nullcontext
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    config = qual.TrainingConfig(profile=qual.QLORA_PROFILE, quantization='bnb_nf4_bf16_v1',
                                 lora_rank=2, lora_alpha=4, target_modules=('q_proj', 'v_proj'),
                                 gradient_accumulation_steps=1, learning_rate=.001, max_length=1024)
    model_config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                               num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)
    def factory():
        torch.manual_seed(723)
        model = LlamaForCausalLM(model_config).to(dtype=torch.bfloat16)
        # Metadata is only an operation fixture; the validator is replaced.
        model.config.quantization_config = {'unit_fixture_unquantized_cpu': True}
        return model
    monkeypatch.setattr(qual, '_capacity_validate_model', lambda model, *_: {'cpu_unit_fixture_only': True})
    shim = SimpleNamespace(**vars(torch))
    shim.tensor = lambda *args, **kwargs: torch.tensor(*args, **{**kwargs, 'device': 'cpu'})
    shim.amp = SimpleNamespace(autocast=lambda *args, **kwargs: nullcontext())
    shim.cuda = SimpleNamespace(empty_cache=lambda: None)
    stages = []
    @contextmanager
    def stage(name):
        stages.append(name)
        yield
    sequence = {'prompt_ids': [1, 5, 8, 12], 'chosen_ids': [16, 20, 2], 'rejected_ids': [19, 24, 2]}
    torch.set_num_threads(1)
    measurements = qual._run_capacity_shape(factory, sequence, config, tmp_path, shim, {'cuda_device': 'cpu'}, stage)
    assert measurements['optimizer_steps'] == 1 and measurements['gradient_norm'] > 0
    assert measurements['changed_trainable_parameters']
    assert measurements['frozen_base_unchanged'] and measurements['reloaded_frozen_base_matched']
    assert measurements['optimizer_state_reloaded'] and measurements['adapter_save_reload_inference_matched']
    assert stages == ['model_setup', 'reference_forward', 'policy_forward_backward', 'optimizer_step',
                      'frozen_reference_recheck', 'adapter_inference_before_save', 'save_and_optimizer_reload',
                      'release_before_reload', 'adapter_reload', 'adapter_inference_after_reload']
