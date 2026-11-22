"""Reviewer-only reference labels never alter model messages or prompt hashes."""
from pathlib import Path
import importlib.util

from test_preference_review import prospective, training_case, export  # noqa: F401
from test_human_review import packet  # noqa: F401
from test_training_data import tree_for
from telemetry_reasoning.eval.review import export_explanation_packet, read_jsonl
from telemetry_reasoning.eval.metrics import RubricConfig
from telemetry_reasoning.models.prompts import build_prompt
from telemetry_reasoning.schemas import Task


def test_reference_labels_are_item_metadata_and_visible_in_preference_ui(prospective, tmp_path):
    receipt = export(prospective, include_reference_labels=True)
    assert receipt['reference_labels'] == 'dataset_mode_and_subtask_v1'
    keys = {r['item_id']: r for r in read_jsonl(prospective['packet'] / 'private_key.jsonl')}
    for item in read_jsonl(prospective['packet'] / 'blinded.jsonl'):
        tree = prospective['trees'][item['task']]
        prompt = build_prompt(tree, keys[item['item_id']]['model_variant'])
        assert item['messages'] == prompt.messages
        assert item['prompt_sha256'] == prompt.prompt_sha256
        assert item['reference_failure_mode'] == tree.metadata.failure_mode.value
        assert item['reference_failed_subtask'] == tree.metadata.failed_subtask.value
    spec = importlib.util.spec_from_file_location('reference_review_ui', Path(__file__).resolve().parents[1] / 'scripts/render_review_ui.py')
    ui = importlib.util.module_from_spec(spec); spec.loader.exec_module(ui)
    ui.render_review_ui(packet_dir=prospective['packet'], output_dir=tmp_path / 'ui')
    html = next((tmp_path / 'ui').glob('*.html')).read_text()
    assert 'Dataset reference:' in html and 'reference_failure_mode' in html


def test_explanation_review_retains_exact_model_context_beside_reference_labels(packet, tmp_path):
    prompt = build_prompt(tree_for(Task.PICK_UP_OBJECT), 'main')
    original_messages = prompt.messages
    output = tmp_path / 'with-context'
    manifest = export_explanation_packet(packet['truth'], packet['indexed'], ['main'], output,
        source_files=[packet['source']], run_files=[packet['manifest']['sources'][1]['path']],
        views={'p': packet['view']}, config=RubricConfig(n_pairs=1), model_prompts={'p': prompt})
    item = read_jsonl(output / 'blinded.jsonl')[0]
    assert item['reference_failure_mode'] == 'position_error'
    assert item['reference_failed_subtask'] == 'grasp'
    assert item['model_input_messages'] == original_messages == prompt.messages
    assert item['prompt_sha256'] == prompt.prompt_sha256
    assert manifest['exact_model_input_context'] is True
