"""Public calibration CLI and strict, independently measured producer regressions."""
from copy import deepcopy
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from telemetry_reasoning.schemas import FailureMode, Task
from telemetry_reasoning.sim import calibrate_failures as calibration
from telemetry_reasoning.sim.calibration_candidates import DEFAULT_CATALOGUE, candidates_for, load_catalogue
from telemetry_reasoning.sim.dataset import load_calibrated_configs
from telemetry_reasoning.sim.producer import atomic_output, producer_inputs, verify_inputs
from test_dataset_retries import FakeEpisodes


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('module', ['calibrate_failures', 'dataset'])
@pytest.mark.parametrize('arguments,code', [(['--help'], 0), (['--spread', 'nan'], 2)])
def test_public_cli_help_and_validation_without_physics(module, arguments, code):
    script = """
import importlib.abc, runpy, sys
class NoPhysics(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'mujoco' or fullname.startswith('mujoco.'):
            raise AssertionError('CLI help/validation imported physics')
sys.meta_path.insert(0, NoPhysics())
sys.argv = ['calibration', *sys.argv[2:]]
runpy.run_module(sys.argv_module, run_name='__main__')
"""
    # Keep the inspected public argv literal; no shell quoting or physics setup.
    script = script.replace('runpy.run_module(sys.argv_module', f"runpy.run_module('telemetry_reasoning.sim.{module}'")
    completed = subprocess.run([sys.executable, '-c', script, 'unused', *arguments],
                               cwd=ROOT, env={**os.environ, 'PYTHONPATH': str(ROOT / 'src')},
                               capture_output=True, text=True)
    assert completed.returncode == code, completed.stderr
    assert 'imported physics' not in completed.stderr


def test_catalogue_is_explicitly_proposed_complete_and_deterministic():
    candidates, provenance = load_catalogue()
    assert provenance['origin'] == 'new_proposed_catalogue'
    assert provenance['historical_catalogue_recovered'] is False
    assert candidates == load_catalogue()[0]
    for task in Task:
        selected, _ = candidates_for(task, pilot=True)
        assert len(selected) == 5
        assert {c.config.mode for c in selected} == set(FailureMode)
        assert all(c.config.delay_s > 0 for c in selected)


@pytest.mark.parametrize('field,value', [
    ('task', 'transport_object'), ('axis', 3), ('axis', True),
    ('magnitude_unit', 'cm'), ('delay_unit', 'ms'), ('delay_s', 0),
    ('delay_s', float('nan')), ('magnitude', float('inf')),
])
def test_catalogue_rejects_invalid_units_task_axis_and_numbers(tmp_path, field, value):
    document = json.loads(DEFAULT_CATALOGUE.read_text())
    document['candidates'][0][field] = value
    path = tmp_path / 'catalogue.json'
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError):
        load_catalogue(path)


def test_calibration_pilot_records_separate_physical_and_controller_outcomes(tmp_path, monkeypatch):
    episodes = FakeEpisodes()
    def run(**kwargs):
        episode = episodes(**kwargs)
        if kwargs.get('failure') is not None and kwargs['failure'].mode == FailureMode.POSITION_ERROR:
            # Controller says failed while independent terminal goal succeeded.
            episode.diagnostics['terminal_state']['final_position'] = [0., 0., .5]
            episode.diagnostics['physical_outcome'] = {'status': 'failed'}  # stale/forged label is ignored
        return episode
    monkeypatch.setattr(calibration, 'run_episode', run)
    output = tmp_path / 'calibration'
    summary = calibration.run_calibration(Task.PICK_UP_OBJECT, 2, 723, .015, .9, output,
                                          pilot=True, invocation=['test', '--pilot'])
    assert summary['configurations_tested'] == 5
    assert summary['controller_physical_disagreements'] == 2
    assert summary['reliable_recommendations'] == 0
    assert summary['historical_calibration_recovered'] is False
    rows = list(csv.DictReader((output / 'calibration_results.csv').open()))
    position = next(r for r in rows if r['mode'] == 'position_error')
    assert position['controller_failures'] == '2' and position['physical_failures'] == '0'
    assert position['accepted_pairs'] == '0' and position['disagreements'] == '2'
    assert json.loads((output / 'run_status.json').read_text())['status'] == 'completed'
    assert (output / 'episodes.jsonl').read_text().count('"role":') == 12
    with pytest.raises(ValueError, match='pilot'):
        load_calibrated_configs([output / 'recommended_configs.csv'])


def test_calibration_never_overwrites_a_destination(tmp_path, monkeypatch):
    output = tmp_path / 'calibration'
    output.mkdir()
    monkeypatch.setattr(calibration, 'run_episode', lambda **kw: pytest.fail('physics must not start'))
    with pytest.raises(ValueError, match='absent'):
        calibration.run_calibration(Task.PICK_UP_OBJECT, 1, 723, .015, .9, output, pilot=True)


def test_failed_calibration_retains_explicit_failed_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(calibration, 'run_episode', lambda **kw: (_ for _ in ()).throw(RuntimeError('synthetic crash')))
    output = tmp_path / 'calibration'
    with pytest.raises(RuntimeError, match='synthetic crash'):
        calibration.run_calibration(Task.PICK_UP_OBJECT, 1, 723, .015, .9, output, pilot=True)
    assert not output.exists()
    failed = next(tmp_path.glob('.calibration.failed-*'))
    assert json.loads((failed / 'run_status.json').read_text())['status'] == 'failed'
    assert (failed / 'producer_inputs.json').is_file()


def test_source_mutation_aborts_publication_and_rejects_reuse(tmp_path, monkeypatch):
    from telemetry_reasoning.sim import producer
    inputs = producer_inputs(invocation=['test'])
    monkeypatch.setattr(producer, 'source_inventory', lambda: {'changed.py': '0' * 64})
    output = tmp_path / 'run'
    with pytest.raises(RuntimeError, match='source changed'):
        with atomic_output(output):
            verify_inputs(inputs)
    assert not output.exists()
    failed = next(tmp_path.glob('.run.failed-*'))
    with pytest.raises(ValueError, match='absent'):
        with atomic_output(failed):
            pytest.fail('failed evidence cannot be resumed/appended')


def test_complete_synthetic_calibration_loads_and_same_size_corruption_is_rejected(tmp_path, monkeypatch):
    """Offline fakes exercise the contract; this is not real calibration evidence."""
    monkeypatch.setattr(calibration, 'run_episode', FakeEpisodes())
    output = tmp_path / 'synthetic-calibration'
    summary = calibration.run_calibration(Task.PICK_UP_OBJECT, 50, 723, .015, .9, output,
                                          invocation=['synthetic-test-only'])
    assert summary['reliable_recommendations'] > 0
    configurations = load_calibrated_configs([output / 'recommended_configs.csv'])
    assert set(configurations[Task.PICK_UP_OBJECT]) == set(FailureMode) - {FailureMode.EXCESSIVE_SPEED}
    assert all(config.delay_s > 0 for values in configurations[Task.PICK_UP_OBJECT].values() for config in values)
    path = output / 'recommended_configs.csv'
    original = path.read_bytes()
    altered = original.replace(b'True', b'Trux', 1)
    assert len(original) == len(altered) and original != altered
    path.write_bytes(altered)
    with pytest.raises(ValueError, match='artifact hash mismatch'):
        load_calibrated_configs([path])
