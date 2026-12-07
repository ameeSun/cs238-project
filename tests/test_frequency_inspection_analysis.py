"""Check that paired seeds, rather than switching orientations, set the sample size."""

import copy
import importlib.util
from pathlib import Path
import unittest

try:
    import numpy  # noqa: F401
except ImportError:
    numpy = None


@unittest.skipIf(numpy is None, "Analysis requires NumPy")
class ClusterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("inspection_analysis", Path("scripts/analyze-frequency-inspection.py"))
        cls.analysis = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.analysis)

    def rows(self):
        rows = []
        for seed in range(70000, 70100):
            for condition in self.analysis.CONDITIONS:
                for reversed_ in ([False] if condition.startswith("seed") else [False, True]):
                    rows.append(dict(seed=seed, condition=condition, reversed=reversed_,
                                     return_=30 if reversed_ else 10, decisions=100,
                                     reversals=1, active_decisions=90, movement_samples=40,
                                     greedy_samples=10, greedy_disagreements=5, movement_disagreements=4,
                                     forced_serve_decisions=1, above_bricks_percent=2, first_life_return=1,
                                     verified_decisions=100, paddle_pixel_checks=2, paddle_pixel_matches=2,
                                     life_losses=5, approaches=[dict(outcome="rebound", large_gap=True)]))
        return rows

    def test_orientations_average_within_seed(self):
        report = self.analysis.summarize(self.rows(), dict(bootstrap_seed=1, bootstrap_repetitions=20))
        result = report["contrasts_with_descriptive_solo_mean"]["periodic-1"]["return_"]
        self.assertEqual(result["seed_blocks"], 100)
        self.assertEqual(result["mean"], 10)
        self.assertEqual(result["ci_low"], 10)
        self.assertEqual(result["ci_high"], 10)

    def test_missing_orientation_rejected_even_if_total_count_unchanged(self):
        rows = self.rows()
        rows[-1] = copy.deepcopy(rows[-2])
        with self.assertRaises(ValueError):
            self.analysis.summarize(rows, dict(bootstrap_seed=1, bootstrap_repetitions=20))

    def test_loss_uses_action_before_counter_drop_and_handoff_boundaries(self):
        import numpy as np
        array = np.zeros((120, 10))
        array[:, 0] = np.arange(120)
        array[:, 5] = 5
        array[110:, 5] = 4  # loss on action 109, the last of first ten handoff decisions
        result = self.analysis.loss_exposure(array, 100)
        self.assertEqual(result, dict(recent_decisions=10, other_decisions=10, recent_losses=1, other_losses=1))
