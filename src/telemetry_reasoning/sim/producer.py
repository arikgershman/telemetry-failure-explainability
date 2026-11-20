"""Source-bound producer inputs, atomic publication, and physical pair checks.

This module is simulator-free. Incomplete runs remain explicitly failed evidence;
there is deliberately no append/resume API for an incompatible source state.
"""
from contextlib import contextmanager
from hashlib import sha256
from importlib import metadata
import json
import math
from pathlib import Path
import platform
import sys
from uuid import uuid4

import numpy as np

from telemetry_reasoning.schemas import RawTelemetryRow, TASK_SUBTASKS, Task
from telemetry_reasoning.sim.outcomes import assess_terminal_outcome
from telemetry_reasoning.sim.replay import compare_telemetry

ROOT = Path(__file__).resolve().parents[3]
ACCEPTANCE_VERSION = 'physical-paired-nonempty-prehistory-v1'


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def fingerprint_inputs(paths):
    return {str(Path(path).resolve()): sha256(Path(path).read_bytes()).hexdigest() for path in sorted(set(map(Path, paths)))}


def source_inventory():
    paths = list((ROOT / 'src/telemetry_reasoning/sim').glob('*.py'))
    paths += [ROOT / 'src/telemetry_reasoning' / name for name in ('schemas.py', 'io.py')]
    return {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def producer_inputs(*, invocation, config_paths=(), calibration_paths=(), parameters=None):
    packages = {}
    for name in ('numpy', 'mujoco', 'pydantic'):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    files = source_inventory()
    return {'producer_input_version': 2, 'source_files': files, 'source_snapshot_sha256': digest(files),
            'config_files': fingerprint_inputs(config_paths), 'calibration_files': fingerprint_inputs(calibration_paths),
            'runtime': {'python': platform.python_version(), 'numpy': packages['numpy'], 'mujoco': packages['mujoco'],
                        'packages': packages, 'platform': platform.platform()},
            'invocation': list(invocation), 'parameters': parameters or {},
            'acceptance_criteria': ACCEPTANCE_VERSION,
            'prehistory_policy': 'all_stored_fields_atol_1e-8_rtol_0_nonempty_required',
            'resume_supported': False}


def bind_producer_context(episode, inputs):
    """Attach authentic run inputs to the simulator's source/model record.

    A calibration run has no preceding calibration input; its empty map stays
    explicit and cannot establish production certification on its own.
    """
    producer = episode.diagnostics.setdefault('producer', {})
    producer.update(contract_version=2, evidence_origin='recorded_at_generation',
                    source_snapshot_sha256=inputs['source_snapshot_sha256'],
                    config_files=inputs['config_files'], calibration_files=inputs['calibration_files'],
                    runtime=inputs['runtime'], invocation=inputs['invocation'],
                    producer_inputs_sha256=digest(inputs))


def verify_inputs(inputs):
    if inputs['source_files'] != source_inventory():
        raise RuntimeError('producer source changed during execution; start a new source-bound run')
    for group in ('config_files', 'calibration_files'):
        if inputs[group] != fingerprint_inputs(inputs[group]):
            raise RuntimeError(f'producer {group} changed during execution')


@contextmanager
def atomic_output(output):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError(f'output destination must be absent: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    staged = output.parent / f'.{output.name}.staging-{uuid4().hex[:12]}'
    staged.mkdir()
    write_json(staged / 'run_status.json', {'status': 'staging', 'intended_output': str(output.resolve())})
    try:
        yield staged
        if output.exists() or output.is_symlink():
            raise ValueError(f'output destination appeared during execution: {output}')
        write_json(staged / 'run_status.json', {'status': 'completed', 'intended_output': str(output.resolve())})
        staged.rename(output)
    except BaseException as exc:
        if staged.exists():
            failed = output.parent / f'.{output.name}.failed-{uuid4().hex[:12]}'
            write_json(staged / 'run_status.json', {'status': 'failed', 'intended_output': str(output.resolve()),
                       'exception_type': type(exc).__name__, 'error': str(exc)})
            staged.rename(failed)
            print(f'Failed producer evidence retained: {failed}', file=sys.stderr)
        raise


def valid_telemetry(task, episode, *, complete=False):
    try:
        rows = [RawTelemetryRow.model_validate(row.model_dump(mode='json')) for row in episode.rows]
        if not rows or rows[0].timestamp != 0:
            return False
        if any(abs(row.timestamp - i * .02) > 1e-8 for i, row in enumerate(rows)):
            return False
        diagnostic = episode.diagnostics
        origin = diagnostic['telemetry_start_sim_s']
        terminal = diagnostic['terminal_state']['simulator_time_s']
        if (not all(type(v) in (int, float) and math.isfinite(v) for v in (origin, terminal))
                or origin < 0 or terminal + 1e-8 < origin + rows[-1].timestamp):
            return False
        if not np.allclose(rows[0].obj_pos, diagnostic['terminal_state']['initial_position'], atol=1e-8, rtol=0):
            return False
        stages = []
        for row in rows:
            if not stages or stages[-1] != row.subtask:
                stages.append(row.subtask)
        expected = list(TASK_SUBTASKS[Task(task)])
        return stages == expected[:len(stages)] and (not complete or stages == expected)
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


def pre_injection_history(nominal, injected):
    """Compare every stored field before actual activation on a common clock."""
    try:
        nd, fd = nominal.diagnostics, injected.diagnostics
        a, b = nd['telemetry_start_sim_s'], fd['telemetry_start_sim_s']
        activation = fd['failure']['first_activation_s']
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in (a, b, activation)):
            raise ValueError('missing finite task origin/activation')
        if abs(a - b) > 1e-8 or activation < b - 1e-8:
            raise ValueError('origins differ or activation precedes origin')
        onset = activation - b
        before = [r for r in nominal.rows if r.timestamp < onset - 1e-8]
        after = [r for r in injected.rows if r.timestamp < onset - 1e-8]
        if not before and not after:
            return {'status': 'unavailable', 'row_count': 0, 'injection_timestamp': onset,
                    'reason': 'No stored observation strictly precedes activation.'}
        comparison = compare_telemetry(before, after)
        return {'status': 'passed' if comparison['matched'] else 'failed',
                'injection_timestamp': onset, **comparison}
    except (KeyError, TypeError, ValueError) as exc:
        return {'status': 'unavailable', 'row_count': 0, 'reason': str(exc)}


def initial_states_match(task, nominal, injected):
    try:
        a, b = nominal.diagnostics, injected.diagnostics
        for field in ('task', 'seed', 'initial_condition_id', 'initialization_policy', 'spread_m'):
            if field not in a or a[field] != b[field]:
                return False
        if a['task'] != Task(task).value:
            return False
        for field in ('initial_offset_xy',):
            if not np.allclose(a[field], b[field], atol=1e-8, rtol=0):
                return False
        sa, sb = a['initial_state'], b['initial_state']
        if sa.get('state_version') != 1 or sb.get('state_version') != 1:
            return False
        for field in ('qpos', 'qvel', 'ctrl', 'simulator_time_s'):
            aa, bb = np.asarray(sa[field], dtype=float), np.asarray(sb[field], dtype=float)
            if aa.size == 0 or aa.shape != bb.shape or not np.all(np.isfinite(aa)) or not np.all(np.isfinite(bb)):
                return False
            if not np.allclose(aa, bb, atol=1e-8, rtol=0):
                return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def pair_acceptance(task, nominal, injected):
    physical = {name: assess_terminal_outcome(task, episode.diagnostics.get('terminal_state'))
                for name, episode in (('nominal', nominal), ('injected', injected))}
    record = {'acceptance_version': ACCEPTANCE_VERSION, 'physical_outcomes': physical,
              'controller_physical_disagreement': {
                  name: outcome['status'] in ('succeeded', 'failed') and
                  (outcome['status'] == 'succeeded') != bool(episode.task_succeeded)
                  for (name, episode), outcome in zip((('nominal', nominal), ('injected', injected)), physical.values())}}
    reason = None
    if not nominal.task_succeeded or not valid_telemetry(task, nominal, complete=True):
        reason = 'nominal_failed'
    elif physical['nominal']['status'] != 'succeeded':
        reason = 'nominal_physical_not_succeeded'
    elif ((injected.diagnostics.get('failure') or {}).get('activated') is not True
          or type(injected.diagnostics['failure'].get('activation_steps')) is not int
          or injected.diagnostics['failure']['activation_steps'] < 1):
        reason = 'not_activated'
    elif injected.task_succeeded:
        reason = 'injection_did_not_fail'
    elif physical['injected']['status'] != 'failed':
        reason = 'injected_physical_not_failed'
    elif not valid_telemetry(task, injected):
        reason = 'no_canonical_telemetry'
    elif not initial_states_match(task, nominal, injected):
        reason = 'initial_state_mismatch'
    else:
        record['pre_injection_history'] = pre_injection_history(nominal, injected)
        if record['pre_injection_history']['status'] != 'passed':
            reason = 'prehistory_' + record['pre_injection_history']['status']
    record.update(accepted=reason is None, rejection_reason=reason)
    return record
