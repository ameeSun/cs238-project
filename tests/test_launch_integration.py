import random
import tempfile
import unittest
from pathlib import Path

from switching.launch_study import ball_state, normalize_launch, restore_recipe, save_recipe
from switching.runner import observation_hash
from switching.snapshots import Snapshot, seed_external


class LaunchIntegrationTests(unittest.TestCase):
    def test_durable_state_matches_untouched_actions_and_external_rng(self) -> None:
        try:
            from switching.policies import ALEEnvironment, load_upstream
            original = load_upstream(Path("third_party/atari-agents"))
            from ale_py import roms
            if not hasattr(roms, "Breakout"):
                self.skipTest("Licensed Breakout ROM is unavailable")
            import torch
        except (ImportError, FileNotFoundError) as error:
            self.skipTest(str(error))
        torch.set_num_threads(1)
        env = ALEEnvironment(original, "Breakout", 49002)
        try:
            observation = env.reset()
            seed_external(123)
            for _ in range(30):
                observation, _, _, _ = env.step(0)
            snapshot = Snapshot.capture(env, observation, 30)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "state.pt"
                save_recipe(env, snapshot, path)
                actions = [2, 3, 0, 2, 3] * 5
                reference = []
                for action in actions:
                    observation, reward, done, _ = env.step(action)
                    reference.append((observation_hash(observation), reward, done, env.status()))
                expected_random = (random.random(), torch.rand(3).tolist())
                payload = torch.load(path, map_location="cpu")
                restore_recipe(env, payload)
                replay = []
                for action in actions:
                    observation, reward, done, _ = env.step(action)
                    replay.append((observation_hash(observation), reward, done, env.status()))
                self.assertEqual(reference, replay)
                self.assertEqual(expected_random, (random.random(), torch.rand(3).tolist()))
                observation = restore_recipe(env, payload)
                observation, launch_actions, _ = normalize_launch(env, observation, 8)
                self.assertTrue(ball_state(env)["present"])
                self.assertEqual(env.decisions, 30 + len(launch_actions))
        finally:
            env.close()
