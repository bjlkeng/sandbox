"""A small JSON contract for one policy snapshot and complete evaluation episodes.

States are environment-owned JSON dictionaries. They may contain observations,
recorded geometry and optional policy/value annotations. Nothing here steps an
environment, evaluates a policy, or keeps an autograd graph. Treat record contents
as snapshots: frozen dataclasses do not make nested dictionaries immutable.
"""
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class EpisodeRecord:
    seed: int
    states: tuple[dict, ...]  # s_0, ..., s_T, including the actual final state.
    actions: tuple[int, ...]
    rewards: tuple[float, ...]  # r_1, ..., r_T.
    terminated: bool
    truncated: bool
    outcome: str
    render_data: dict = field(default_factory=dict)

    @property
    def length(self):
        return len(self.actions)

    @property
    def return_(self):
        return sum(self.rewards)


@dataclass(frozen=True)
class Recording:
    metadata: dict
    episodes: tuple[EpisodeRecord, ...]
    overlays: dict = field(default_factory=dict)

    def validate(self):
        m = self.metadata
        if not isinstance(m, dict):
            raise ValueError('metadata must be a dictionary')
        for name in ('environment', 'algorithm', 'label', 'selection'):
            if not isinstance(m.get(name), str) or not m[name].strip():
                raise ValueError(f'nonempty metadata.{name} required')
        for name in ('environment_settings', 'algorithm_settings', 'evaluation', 'versions'):
            if not isinstance(m.get(name), dict):
                raise ValueError(f'metadata.{name} must be a dictionary')
        evaluation = m['evaluation']
        if evaluation.get('mode') not in ('stochastic', 'greedy'):
            raise ValueError('evaluation mode must be stochastic or greedy')
        for key in ('cap', 'action_seed'):
            if key not in evaluation or (evaluation[key] is not None and
                    (type(evaluation[key]) is not int or evaluation[key] < (1 if key == 'cap' else 0))):
                raise ValueError(f'explicit evaluation.{key} required (integer or None)')
        dt = m.get('timestep_seconds')
        if type(dt) not in (int, float) or not math.isfinite(dt) or dt <= 0:
            raise ValueError('positive finite timestep_seconds required')
        if m.get('snapshot_kind') == 'checkpoint':
            for key in ('train_interactions', 'training_seed'):
                if type(m.get(key)) is not int or m[key] < 0:
                    raise ValueError(f'checkpoint requires nonnegative {key}')
            if not isinstance(m.get('checkpoint'), str) or not m['checkpoint']:
                raise ValueError('checkpoint reference required')
        elif m.get('snapshot_kind') == 'frozen_policy':
            if m.get('train_interactions') is not None:
                raise ValueError('frozen-policy fixture must not invent training interactions')
        else:
            raise ValueError('snapshot_kind must be checkpoint or frozen_policy')
        if not self.episodes or not isinstance(self.overlays, dict):
            raise ValueError('nonempty episodes and dictionary overlays required')
        if len({e.seed for e in self.episodes}) != len(self.episodes):
            raise ValueError('distinct evaluation seeds required within a snapshot')
        for e in self.episodes:
            if type(e.seed) is not int or e.seed < 0:
                raise ValueError('episode seed must be a nonnegative integer')
            if not e.length or len(e.states) != e.length + 1 or len(e.rewards) != e.length:
                raise ValueError('T actions/rewards and T+1 states required')
            if not all(isinstance(s, dict) for s in e.states):
                raise ValueError('states must be JSON dictionaries')
            if not all(type(a) is int and a >= 0 for a in e.actions):
                raise ValueError('nonnegative integer actions required')
            if not all(type(r) in (int, float) and math.isfinite(r) for r in e.rewards):
                raise ValueError('finite rewards required')
            if type(e.terminated) is not bool or type(e.truncated) is not bool or not (e.terminated or e.truncated):
                raise ValueError('record complete episodes with explicit boolean ending flags')
            if not isinstance(e.outcome, str) or not e.outcome or not isinstance(e.render_data, dict):
                raise ValueError('outcome and dictionary render_data required')
        _json_value(asdict(self))
        return self


def _json_value(value):
    """Reject tensors, nonfinite numbers, and silently coerced JSON object keys."""
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            _json_value(item)
        return
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        for item in value.values():
            _json_value(item)
        return
    raise ValueError('recordings require finite JSON data with string object keys')


def record_bytes(record):
    record.validate()
    return (json.dumps({'schema_version': 1, **asdict(record)}, sort_keys=True,
                       separators=(',', ':'), allow_nan=False) + '\n').encode()


def record_digest(record):
    return hashlib.sha256(record_bytes(record)).hexdigest()


def save_recording(record, path):
    data = record_bytes(record)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as handle:
        handle.write(data)
    return path


def load_recording(path):
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or type(data.get('schema_version')) is not int or data.pop('schema_version', None) != 1 or set(data) != {'metadata', 'episodes', 'overlays'}:
        raise ValueError('unsupported recording schema')
    episodes = []
    for row in data['episodes']:
        row = dict(row)
        for key in ('states', 'actions', 'rewards'):
            row[key] = tuple(row[key])
        episodes.append(EpisodeRecord(**row))
    return Recording(data['metadata'], tuple(episodes), data['overlays']).validate()
