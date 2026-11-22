"""Returned diagnostics are verified without treating failures as qualification."""
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location('verify_capacity', Path(__file__).resolve().parents[1] / 'scripts/verify_training_capacity.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.fixture
def returned(tmp_path):
    source = tmp_path / 'source'
    models = source / 'src/telemetry_reasoning/models'
    models.mkdir(parents=True)
    (models / 'training_qualification.py').write_text('# frozen fixture implementation\n')
    (source / 'configs').mkdir()
    config = source / 'configs/training-qualification-qlora-v1.yaml'
    config.write_text('training: {profile: fixture}\n')
    plan = tmp_path / 'shape_plan.json'
    plan.write_text(json.dumps({'probe_lengths': [24576, 32768, 49152, 57344]}))
    results = tmp_path / 'results'
    output = results / 'capacity'
    output.mkdir(parents=True)
    (results / 'runner_exit.json').write_text(json.dumps({'script_exit_code': 0, 'input_hash_recheck_exit_code': 0}))
    artifacts = {}
    for length in [24576, 32768, 49152, 57344]:
        for name in ('complete_token_sequences.json', 'ref_log_probs.json', 'optimizer.pt',
                     'adapter/adapter_config.json', 'adapter/adapter_model.safetensors',
                     'loaded_model_placement.json', 'reloaded_model_placement.json'):
            relative = f'shape-{length}/{name}'
            artifact = output / relative
            artifact.parent.mkdir(parents=True, exist_ok=True)
            artifact.write_text('fixture only: ' + relative)
            artifacts[relative] = MODULE.fingerprint(artifact)
    receipt = {'status': 'completed', 'synthetic': True, 'qualified_for_project_training': False,
               'training_acceptance': 'synthetic_memory_probe_only', 'optimizer_acceptance': 'synthetic_api_smoke_only',
               'shape_plan': json.loads(plan.read_bytes()), 'shape_plan_sha256': MODULE.fingerprint(plan)['sha256'],
               'probe_lengths': [24576, 32768, 49152, 57344],
               'implementation_sha256': {'/remote/source/src/telemetry_reasoning/models/' + path.name:
                                         MODULE.fingerprint(path)['sha256'] for path in models.glob('*.py')},
               'config_sha256': MODULE.fingerprint(config)['sha256'], 'artifacts': artifacts,
               'runtime': {'cuda_device': 0},
               'probes': [{'total_tokens': n, 'status': 'passed', 'operations': {
                   'optimizer_steps': 1, 'frozen_base_unchanged': True, 'optimizer_state_reloaded': True,
                   'adapter_save_reload_inference_matched': True, 'parameter_update_verified': True,
                   'reloaded_frozen_base_matched': True, 'activation_checkpointing_enabled_for_backward': True,
                   'changed_trainable_parameters': ['lora_B'], 'loss': .69, 'gradient_norm': .01,
                   'frozen_reference_check': {'before': [-12., -13.], 'after': [-12., -13.], 'atol': .02},
                   **{key: {'validated': True, 'expected_cuda_device': 0, 'parameter_tensors': 1,
                            'parameter_devices': {'cuda:0': 1}, 'buffer_devices': {}, 'offload_hook_modules': []}
                      for key in ('loaded_model_placement', 'reloaded_model_placement')}}}
                          for n in [24576, 32768, 49152, 57344]],
               'events': [{'total_tokens': n, 'stage': stage, 'status': 'passed'}
                          for n in [24576, 32768, 49152, 57344] for stage in (
                              'model_setup', 'reference_forward', 'policy_forward_backward', 'optimizer_step',
                              'frozen_reference_recheck', 'adapter_inference_before_save', 'save_and_optimizer_reload',
                              'release_before_reload', 'adapter_reload', 'adapter_inference_after_reload')]}
    return results, plan, receipt, source


def write_receipt(results, receipt):
    (results / 'capacity/memory_ceiling_probe.json').write_text(json.dumps(receipt))


def test_completed_shapes_never_qualify_training(returned):
    results, plan, receipt, source = returned
    write_receipt(results, receipt)
    report = MODULE.verify_return(results, plan, source)
    assert report['completed_lengths'] == receipt['probe_lengths']
    assert report['qualified_for_project_training'] is False
    assert report['artifacts_checked'] == 28
    assert report['claimed_completed_lengths'] == report['completed_lengths']


@pytest.mark.parametrize('problem', ['hash', 'plan', 'ordering', 'optimizer', 'qualification',
                                    'success_without_completion', 'gradient', 'reference', 'journal',
                                    'source', 'config', 'missing_inventory', 'missing_shape_artifact', 'module_set'])
def test_corrupt_or_contradictory_return_refuses(returned, problem):
    results, plan, receipt, source = returned
    if problem == 'hash':
        (results / 'capacity/shape-24576/optimizer.pt').write_text('changed')
    if problem == 'plan': receipt['shape_plan_sha256'] = 'bad'
    if problem == 'ordering': receipt['probes'].reverse()
    if problem == 'optimizer': receipt['probes'][0]['operations']['optimizer_steps'] = 0
    if problem == 'qualification': receipt['qualified_for_project_training'] = True
    if problem == 'success_without_completion': receipt['status'] = 'running'
    if problem == 'gradient': receipt['probes'][0]['operations']['gradient_norm'] = 0
    if problem == 'reference': receipt['probes'][0]['operations']['frozen_reference_check']['after'][0] += 1
    if problem == 'journal': receipt['events'].pop()
    if problem == 'source': receipt['implementation_sha256'] = {'bad.py': '0' * 64}
    if problem == 'config': receipt['config_sha256'] = '0' * 64
    if problem == 'missing_inventory': receipt['artifacts'] = {}
    if problem == 'missing_shape_artifact': receipt['artifacts'].pop('shape-24576/optimizer.pt')
    if problem == 'module_set': (source / 'src/telemetry_reasoning/models/extra.py').write_text('# new module')
    write_receipt(results, receipt)
    with pytest.raises(ValueError): MODULE.verify_return(results, plan, source)


def test_interrupted_receipt_keeps_partial_coverage(returned):
    results, plan, receipt, source = returned
    receipt.update(status='running', active_stage='policy_forward_backward', artifacts={})
    receipt['probes'] = receipt['probes'][:2]
    receipt['probes'][-1].update(status='running', operations={})
    write_receipt(results, receipt)
    (results / 'runner_exit.json').write_text(json.dumps({'script_exit_code': 2, 'input_hash_recheck_exit_code': 0}))
    report = MODULE.verify_return(results, plan, source)
    assert report['completed_lengths'] == []
    assert report['claimed_completed_lengths'] == [24576]
    assert report['artifact_verification'] == 'receipt_only_unverified_artifacts'
    assert report['failed_or_active_stage'] == 'policy_forward_backward'
    assert report['qualified_for_project_training'] is False


def test_interrupted_receipt_only_verifies_shapes_with_complete_artifact_inventory(returned):
    results, plan, receipt, source = returned
    receipt.update(status='running', active_stage='policy_forward_backward')
    receipt['probes'] = receipt['probes'][:2]
    receipt['probes'][-1].update(status='running', operations={})
    receipt['artifacts'] = {name: value for name, value in receipt['artifacts'].items()
                            if name.startswith('shape-24576/')}
    write_receipt(results, receipt)
    (results / 'runner_exit.json').write_text(json.dumps({'script_exit_code': 2, 'input_hash_recheck_exit_code': 0}))
    report = MODULE.verify_return(results, plan, source)
    assert report['completed_lengths'] == report['claimed_completed_lengths'] == [24576]
    assert report['artifact_verification'] == 'passed'
