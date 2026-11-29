import json
from pathlib import Path
import sys
import tempfile
import unittest

import gymnasium as gym
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from state_adapter import save, restore, read_snapshot, write_snapshot


class AdapterTest(unittest.TestCase):
    def test_round_trip_and_rng(self):
        env = gym.make('Pendulum-v1'); env.reset(seed=7)
        for _ in range(25): env.step(np.array([0.3], dtype=np.float32))
        snap = save(env)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'snap.json'; write_snapshot(p, snap)
            other = gym.make('Pendulum-v1')
            obs = restore(other, read_snapshot(p))
        np.testing.assert_array_equal(obs, env.unwrapped._get_obs())
        self.assertEqual(save(other), snap)
        self.assertEqual(env.unwrapped.np_random.random(), other.unwrapped.np_random.random())
        env.close(); other.close()

    def test_time_limit_and_no_reset(self):
        env = gym.make('Pendulum-v1'); env.reset(seed=3)
        for _ in range(150): env.step(np.array([0.0], dtype=np.float32))
        snap = json.loads(json.dumps(save(env)))
        other = gym.make('Pendulum-v1')
        other.reset = lambda *a, **kw: self.fail('restore called reset')
        restore(other, snap)
        for i in range(50):
            _, _, terminated, truncated, _ = other.step(np.array([0.0], dtype=np.float32))
            self.assertFalse(terminated)
            self.assertEqual(truncated, i == 49)
        env.close(); other.close()


if __name__ == '__main__': unittest.main()
