"""Exact observation restoration with a real ROM and recorded action fixture."""

import json
import unittest
from pathlib import Path

from switching.runner import EvaluationRunner
from tests.fixtures import MemorySink


class RestoreIntegrationTests(unittest.TestCase):
    def test_midgame_restore_matches_untouched_continuation(self) -> None:
        try:
            from switching.policies import ALEEnvironment, load_upstream
            original = load_upstream(Path("third_party/atari-agents"))
            from ale_py import roms
            if not hasattr(roms, "Breakout"):
                self.skipTest("Licensed Breakout ROM is unavailable")
        except (ImportError, FileNotFoundError) as error:
            self.skipTest(str(error))
        fixture = json.loads((Path(__file__).parent / "fixtures/ale-restore-actions.json").read_text())
        runner = EvaluationRunner(lambda seed: ALEEnvironment(original, "Breakout", seed), {}, MemorySink())
        for horizon in (1, 1000):
            with self.subTest(horizon=horizon):
                report = runner.verify_replay(fixture["environment_seed"], fixture["exploration_seed"],
                                              fixture["prefix_actions"], fixture["replay_actions"][:horizon])
                self.assertTrue(report["passed"])
                self.assertEqual(report["compared_decisions"], horizon)


if __name__ == "__main__":
    unittest.main()
