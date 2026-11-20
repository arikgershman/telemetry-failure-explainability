"""Cross-component handoff regressions. Fake GPU fixtures are never hardware evidence."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest
import yaml

from telemetry_reasoning import experiments as exp, gpu_qualification as qual
from telemetry_reasoning.models.llm import Generation, execution_policy, load_llm_config
from telemetry_reasoning.models.prompts import build_prompt, restore_prompt
from telemetry_reasoning.models.prompt_serialization import SERIALIZATIONS
from telemetry_reasoning.schemas import Task
from test_gpu_qualification import prepared  # noqa: F401
from test_prompts import computed, synthetic_tree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import compare_protocols
import render_review_ui


@pytest.mark.parametrize('serialization', SERIALIZATIONS)
@pytest.mark.parametrize('variant', ['baseline_2', 'baseline_3', 'main'])
def test_reviewed_prompt_restoration_retains_all_bytes(serialization, variant):
    prompt = build_prompt(computed(synthetic_tree(Task.PICK_UP_OBJECT, 1)), variant, serialization=serialization)
    restored = restore_prompt(prompt.messages, variant, serialization=serialization)
    assert restored == prompt
    bad = prompt.messages
    bad[1]['content'] = 'Changed instructions. ' + bad[1]['content']
    with pytest.raises(ValueError, match='template'):
        restore_prompt(bad, variant, serialization=serialization)


@pytest.mark.parametrize('raw', ['not JSON', '{"truncated":', None])
def test_raw_control_qualification_preserves_parse_errors_as_mechanical_only(prepared, monkeypatch, raw):
    path = prepared.bundle / 'configs/llm.yaml'
    cfg = yaml.safe_load(path.read_text())
    cfg['llm']['decoding_constraint'] = 'none'
    path.write_text(yaml.safe_dump(cfg))
    for row in prepared.manifest['token_budget']:
        row.pop('output_constraint', None)
        row['prompt_sha256'] = build_prompt(
            qual._prompt(prepared.bundle, row, prepared.config)[0], row['model_variant'],
            template_dir=prepared.config.prompt_dir).prompt_sha256
    prepared.manifest['files'] = exp._inventory(prepared.bundle, ('bundle_manifest.json',))
    exp._write(prepared.bundle / 'bundle_manifest.json', prepared.manifest)
    original_provenance = prepared.backend.provenance
    original_generate = prepared.backend.generate
    def generate(self, prompt):
        result = original_generate(self, prompt)
        return result if raw is None else Generation(raw, 10, 25, 'tokenizer', 'length')
    def provenance(self):
        result = original_provenance(self)
        result['constraints'] = []
        return result
    monkeypatch.setattr(prepared.backend, 'generate', generate)
    monkeypatch.setattr(prepared.backend, 'provenance', provenance)
    receipt = qual.qualify_experiment(bundle=prepared.bundle, kernel_report=prepared.kernel, output_dir=prepared.output)
    assert receipt['status'] == 'passed', receipt['failures']
    assert qual.verify_qualification(prepared.bundle, prepared.output) == receipt
    prediction = json.loads((prepared.output / 'inference/main.jsonl').read_text())
    assert prediction['status'] == ('abstain' if raw is None else 'error')
    if raw is not None:
        completion = json.loads((prepared.output / 'inference/completions.jsonl').read_text())
        assert completion['text'] == raw and completion['status'] == 'error'


def test_reviewer_allocation_covers_required_raters_and_refuses_understaffing():
    items = [{'item_id': str(i)} for i in range(10)]
    assignment = render_review_ui._assign_reviewer_cohorts(items, ['r1', 'r2', 'r3'], 1, 723, 2)
    for item in items:
        assert sum(item in subset for _, subset in assignment) >= 2
    with pytest.raises(ValueError, match='min_raters'):
        render_review_ui._assign_reviewer_cohorts(items, ['r1'], 0, 723, 2)


def test_paired_bootstrap_rejects_changed_truth():
    from telemetry_reasoning.eval.metrics import paired_grouped_delta_uncertainty, TruthRecord, _outcome
    a = [(TruthRecord('p', 'pick_up_object', 'grasp', 'position_error'), _outcome(None))]
    b = [(TruthRecord('p', 'pick_up_object', 'grasp', 'orientation_error'), _outcome(None))]
    with pytest.raises(ValueError, match='truth cohorts'):
        paired_grouped_delta_uncertainty(a, b, {'p': 'c'})


def test_protocol_comparison_allows_only_declared_config_differences(tmp_path, monkeypatch):
    from telemetry_reasoning.models.llm import LLMConfig
    from telemetry_reasoning.eval.contracts import PredictionRecord
    manifests = {}
    paths = []
    for name, constraint in [('raw', 'none'), ('constrained', 'observed_json_v2')]:
        bundle, results = tmp_path / name / 'bundle', tmp_path / name / 'results'
        (bundle / 'configs').mkdir(parents=True)
        config = LLMConfig(device='cuda', dtype='bfloat16', decoding_constraint=constraint,
                           prompt_serialization='telemetry_columnar_v1', max_new_tokens=2048)
        (bundle / 'configs/llm.yaml').write_text(yaml.safe_dump({'llm': config.model_dump(mode='json')}))
        budget = []
        for task in exp.TASKS:
            source, dest = bundle / 'tasks' / task, results / task / 'inference'
            source.mkdir(parents=True); dest.mkdir(parents=True)
            stage = 'grasp' if task == 'pick_up_object' else 'reach_target'
            (source / 'metadata.csv').write_text(f'pair_id,task,failed_subtask,failure_mode\np,{task},{stage},position_error\n')
            record = PredictionRecord(pair_id='p', model_variant='main', predicted_failure_mode=None,
                                      predicted_subtask=None, explanation='Synthetic unit comparison.',
                                      evidence=[], status='abstain', backend='hf')
            (dest / 'main.jsonl').write_text(record.model_dump_json()+'\n')
            exp._write(dest / 'run_manifest.json', {'requests': [{'pair_id': 'p', 'model_variant': 'main'}],
                                                   'backend_provenance': {'runtime': {'torch': 'unit-fixture'}}})
            budget.append({'task': task, 'pair_id': 'p', 'model_variant': 'main', 'fits': True})
        manifests[bundle] = {'split': 'dev', 'scope': 'unit-fixture', 'pair_counts': {t: 1 for t in exp.TASKS},
                             'files': {'configs/llm.yaml': exp._fingerprint(bundle/'configs/llm.yaml'), 'tasks/input': {'sha256': 'a'*64}},
                             'source_files': {}, 'tokenizer': {}, 'token_budget': budget,
                             'condition': {'condition_version': 1, 'name': 'base', 'variants': ['main']}}
        paths.append((bundle, results))
    monkeypatch.setattr(compare_protocols.exp, 'verify_experiment', lambda b: deepcopy(manifests[b]))
    monkeypatch.setattr(compare_protocols.er, 'verify_gpu_results', lambda *a, **k: {
        'backend': 'hf', 'synthetic': False, 'real_model_acceptance': True})
    args = dict(baseline_bundle=paths[0][0], baseline_results=paths[0][1], constrained_bundle=paths[1][0], constrained_results=paths[1][1])
    report = compare_protocols.compare_protocols(**args)
    assert report['parser_policy_matched'] and report['deltas_constrained_minus_baseline']['coverage_fit_delta'] == 0
    manifests[paths[1][0]]['files']['tasks/input'] = {'sha256': 'b'*64}
    with pytest.raises(ValueError, match='manifest_meta'):
        compare_protocols.compare_protocols(**args)


def test_cohort_selection_preserves_partial_groups_without_test_access(tmp_path):
    import select_preference_cohort as selector
    handoff = tmp_path / 'handoff'; (handoff/'tasks').mkdir(parents=True)
    exp._write(handoff/'dataset_manifest.json', {'release_status': 'certified'})
    rows = []
    for task in exp.TASKS:
        pairs = {}
        for i in range(4):
            split = 'train' if i < 2 else 'dev'
            pair = str(i)
            pairs[pair] = {'split': split, 'initial_condition_id': str(i//2), 'failure_mode': 'position_error'}
            rows.append({'task': task, 'pair_id': pair, 'split': split, 'initial_condition_id': str(i//2),
                         'model_variant': 'main', 'serialization': 'telemetry_columnar_v1', 'status': 'counted',
                         'input_tokens': 3000 if task == 'transport_object' and i == 3 else 200,
                         'prompt_sha256': 'a'*64})
        exp._write(handoff/'tasks'/f'{task}.json', {'pairs': pairs})
    audit = tmp_path/'audit.json'
    exp._write(audit, {'inputs': [], 'rows': rows})
    report = selector.select_cohort(handoff, [audit], context_tokens=1024, reserved_output_tokens=100,
                                    train_groups_per_task=1, dev_groups_per_task=1)
    assert report['counts'] == {'train': 4, 'dev': 3}
    assert report['human_review_complete'] is False and report['gpu_training_qualified'] is False
    assert [g['selected_pairs'] for g in report['groups'] if not g['complete']] == [1]
    assert all(r['split'] != 'test' for r in report['pairs'])
    bad = deepcopy(rows); bad[0]['split'] = 'test'
    exp._write(audit, {'inputs': [], 'rows': bad})
    with pytest.raises(ValueError, match='test rows'):
        selector.select_cohort(handoff, [audit])


def test_memory_probe_retains_failed_weight_setup_without_training_acceptance(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from telemetry_reasoning.models import training_qualification as training_qual
    monkeypatch.setattr(training_qual, '_runtime', lambda **kw: (SimpleNamespace(bfloat16='unit'), {'cuda_device': 0}))
    def fail(*a, **k):
        raise ValueError('unit fixture weight setup failure')
    monkeypatch.setitem(sys.modules, 'peft', SimpleNamespace(LoraConfig=object, get_peft_model=object))
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=fail), BitsAndBytesConfig=lambda **kw: kw, set_seed=lambda x: None))
    out = tmp_path/'memory'
    with pytest.raises(ValueError, match='unit fixture'):
        training_qual.probe_memory_ceilings(out, exp.ROOT/'configs/training-qualification-qlora-v1.yaml', [1024])
    report = exp._json(out/'memory_ceiling_probe.json')
    assert report['status'] == 'failed' and report['qualified_for_project_training'] is False
    assert report['optimizer_acceptance'] == 'not_accepted'
