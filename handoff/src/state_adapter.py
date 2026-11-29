"""Explicit, JSON-serializable state for Gymnasium 0.29.1 Pendulum-v1."""
import copy
import hashlib
import json

import numpy as np
from gymnasium.wrappers import TimeLimit, OrderEnforcing, PassiveEnvChecker

FIELDS = {
    TimeLimit: ('_elapsed_steps', '_max_episode_steps'),
    OrderEnforcing: ('_has_reset', '_disable_render_order_enforcing'),
    PassiveEnvChecker: ('checked_reset', 'checked_step', 'checked_render', 'close_called'),
}


def wrapper_chain(env):
    wrappers = []
    while env is not env.unwrapped:
        kind = type(env)
        if kind not in FIELDS:
            raise ValueError(f'Unsupported wrapper {kind!r}; its state must be audited')
        wrappers.append(env)
        env = env.env
    return wrappers


def save(env):
    base = env.unwrapped
    payload = {
        'version': 1,
        'state': np.asarray(base.state, dtype=np.float64).tolist(),
        'rng_state': copy.deepcopy(base.np_random.bit_generator.state),
        'last_u': None if base.last_u is None else float(base.last_u),
        'raw_observation': base._get_obs().tolist(),
        'wrappers': [dict(type=type(w).__name__, fields={key: getattr(w, key) for key in FIELDS[type(w)]})
                     for w in wrapper_chain(env)],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'))
    payload['snapshot_id'] = 'snap-' + hashlib.sha256(canonical.encode()).hexdigest()[:20]
    return payload


def restore(env, snapshot):
    payload = copy.deepcopy(snapshot)
    ident = payload.pop('snapshot_id')
    canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'))
    if ident != 'snap-' + hashlib.sha256(canonical.encode()).hexdigest()[:20]:
        raise ValueError('Snapshot integrity check failed')
    wrappers = wrapper_chain(env)
    if [type(w).__name__ for w in wrappers] != [w['type'] for w in payload['wrappers']]:
        raise ValueError('Wrapper chain mismatch')
    for wrapper, saved in zip(wrappers, payload['wrappers']):
        for key, value in saved['fields'].items():
            setattr(wrapper, key, value)
    base = env.unwrapped
    base.state = np.array(payload['state'], dtype=np.float64)
    base.np_random.bit_generator.state = copy.deepcopy(payload['rng_state'])
    base.last_u = payload['last_u']
    obs = np.asarray(payload['raw_observation'], dtype=np.float32)
    if not np.array_equal(obs, base._get_obs()):
        raise ValueError('Saved observation does not match state')
    return obs


def write_snapshot(path, snapshot):
    path.write_text(json.dumps(snapshot, indent=2, sort_keys=True) + '\n')


def read_snapshot(path):
    return json.loads(path.read_text())
