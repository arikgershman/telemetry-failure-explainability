"""Strict proposed calibration catalogue; no historical magnitudes are recovered.

Catalogue entries retain explicit units and IDs. Their file order is the public,
deterministic candidate order; a pilot selects the first entry of each mode.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

from telemetry_reasoning.schemas import FailureMode, Subtask, Task
from telemetry_reasoning.sim.failures import FailureConfig, validate_config

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CATALOGUE = ROOT / 'configs/failure-candidates-v1.json'
RELEASE_MODES = (FailureMode.POSITION_ERROR, FailureMode.ORIENTATION_ERROR,
                 FailureMode.INADEQUATE_GRIP_STRENGTH, FailureMode.EARLY_GRIPPER_RELEASE)
UNITS = {
    FailureMode.POSITION_ERROR: 'm',
    FailureMode.ORIENTATION_ERROR: 'rad',
    FailureMode.INADEQUATE_GRIP_STRENGTH: 'panda_gripper_ctrl_0_closed_255_open',
    FailureMode.EARLY_GRIPPER_RELEASE: 'release_trigger',
    FailureMode.EXCESSIVE_SPEED: 'speed_multiplier',
}


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    task: Task
    config: FailureConfig
    magnitude_unit: str


def config_dict(config):
    return {'mode': config.mode.value, 'subtask': config.subtask.value,
            'magnitude': float(config.magnitude), 'axis': int(config.axis),
            'delay_s': float(config.delay_s)}


def validate_candidate(task, config, *, magnitude_unit, delay_unit='s'):
    """Reject unit ambiguity and irrelevant axes before loading MuJoCo."""
    task = Task(task)
    validate_config(task, config)
    if magnitude_unit != UNITS[config.mode] or delay_unit != 's':
        raise ValueError('candidate magnitude/delay units do not match the mechanism')
    if type(config.axis) is not int or config.axis not in (0, 1, 2):
        raise ValueError('axis must be an integer in [0, 2]')
    if config.mode not in (FailureMode.POSITION_ERROR, FailureMode.ORIENTATION_ERROR) and config.axis != 0:
        raise ValueError('nonspatial mechanisms require canonical axis 0')
    if config.mode == FailureMode.EARLY_GRIPPER_RELEASE and config.magnitude != 1:
        raise ValueError('release_trigger magnitude must equal 1')
    if not math.isfinite(config.delay_s) or config.delay_s <= 0:
        raise ValueError('new candidates require positive delay_s for pre-activation observations')


def load_catalogue(path=DEFAULT_CATALOGUE):
    path = Path(path)
    data = path.read_bytes()
    document = json.loads(data)
    if (not isinstance(document, dict) or set(document) != {'schema_version', 'catalogue_id', 'origin', 'historical_catalogue_recovered',
                          'description', 'candidates'} or document['schema_version'] != 1
            or document['catalogue_id'] != 'failure-candidates-v1'
            or document['origin'] != 'new_proposed_catalogue'
            or document['historical_catalogue_recovered'] is not False):
        raise ValueError('unsupported or ambiguous candidate catalogue provenance')
    candidates, ids, identities = [], set(), set()
    fields = {'candidate_id', 'task', 'mode', 'subtask', 'magnitude', 'axis', 'delay_s',
              'magnitude_unit', 'delay_unit'}
    if not isinstance(document['candidates'], list) or not document['candidates']:
        raise ValueError('catalogue requires candidates')
    for row in document['candidates']:
        if not isinstance(row, dict) or set(row) != fields:
            raise ValueError('candidate fields differ from catalogue schema')
        candidate_id = row['candidate_id']
        if not isinstance(candidate_id, str) or not candidate_id or candidate_id in ids:
            raise ValueError('candidate_id must be nonempty and unique')
        for name in ('magnitude', 'delay_s'):
            if type(row[name]) not in (int, float) or not math.isfinite(row[name]):
                raise ValueError(f'{name} must be finite numeric data')
        config = FailureConfig(mode=FailureMode(row['mode']), subtask=Subtask(row['subtask']),
                               magnitude=row['magnitude'], delay_s=row['delay_s'], axis=row['axis'])
        task = Task(row['task'])
        validate_candidate(task, config, magnitude_unit=row['magnitude_unit'], delay_unit=row['delay_unit'])
        identity = (task, config)
        if identity in identities:
            raise ValueError('duplicate candidate configuration')
        ids.add(candidate_id)
        identities.add(identity)
        candidates.append(Candidate(candidate_id, task, config, row['magnitude_unit']))
    for task in Task:
        if {c.config.mode for c in candidates if c.task == task} != set(FailureMode):
            raise ValueError(f'{task.value} requires all five mechanisms')
    provenance = {key: document[key] for key in ('schema_version', 'catalogue_id', 'origin',
                                                'historical_catalogue_recovered', 'description')}
    provenance.update(path=str(path.resolve()), sha256=sha256(data).hexdigest(),
                      candidate_count=len(candidates), ordering='explicit_catalogue_file_order')
    return candidates, provenance


def candidates_for(task, path=DEFAULT_CATALOGUE, *, pilot=False):
    candidates, provenance = load_catalogue(path)
    selected = [c for c in candidates if c.task == Task(task)]
    if pilot:
        seen = set()
        selected = [c for c in selected if not (c.config.mode in seen or seen.add(c.config.mode))]
    return selected, provenance
