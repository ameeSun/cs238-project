"""Original network/inference checks with synthetic weights, NOT pretrained baselines."""

import gzip
import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path

from switching.config import Checkpoint, Condition, EpisodeSeed, Experiment
from switching.runner import EvaluationRunner
from tests.fixtures import Game, MemorySink


AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ("torch", "ale_py", "gym", "cv2"))
ROOT = Path(__file__).resolve().parents[1] / "third_party/atari-agents"


@unittest.skipUnless(AVAILABLE and (ROOT / "provenance.json").exists(), "Optional original Atari dependencies/sources unavailable")
class OriginalInferenceTests(unittest.TestCase):
    def test_loaded_policy_matches_upstream_action_rule_through_runner(self) -> None:
        import torch
        from switching.policies import TorchPolicy, load_upstream
        torch.set_num_threads(1)
        try:
            original = load_upstream(ROOT)
        except ImportError as error:
            self.skipTest(f"Original inference runtime is not usable: {error}")
        model = original.AtariNet(2).eval()

        class TensorGame(Game):
            def tensor(self):
                return torch.tensor(self.history, dtype=torch.uint8).view(1, 4, 1, 1).expand(1, 4, 84, 84).clone()

            def reset(self):
                super().reset()
                return self.tensor()

            def step(self, action):
                _, reward, done, info = super().step(action)
                return self.tensor(), reward, done, info

        class Reference:
            def act(self, observation, epsilon):
                with torch.no_grad():
                    return original._epsilon_greedy(observation, model, eps=epsilon)[0]

            def greedy(self, observation):
                with torch.no_grad():
                    return model(observation).max(1)[1].item()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic-model.gz"
            with gzip.open(path, "wb") as stream:
                torch.save({"estimator_state": model.state_dict()}, stream)
            entry = Checkpoint("loaded", "Breakout", 0, str(path), hashlib.sha256(path.read_bytes()).hexdigest(), "synthetic-test-fixture")
            loaded = TorchPolicy(original, entry, 2)
            sink = MemorySink()
            exp = Experiment("Breakout", "pilot", (EpisodeSeed(7, 8, 9),),
                             (Condition("loaded", "solo", ("loaded",)),
                              Condition("reference", "solo", ("reference",))), epsilon=0.4)
            EvaluationRunner(TensorGame, {"loaded": loaded, "reference": Reference()}, sink).run(exp)
            traces = {}
            for name in ("loaded", "reference"):
                traces[name] = [(r["action"], r["reward"], r["observation_sha256"])
                                for r in sink.records if r["type"] == "step" and r["condition"] == name]
            self.assertEqual(traces["loaded"], traces["reference"])


if __name__ == "__main__":
    unittest.main()
