import copy
import unittest
from unittest.mock import patch

import numpy as np

from switching import recovery_study
from switching.recovery_panel import AGENTS, PAIRS, BranchSink, actual_controller, branches, role_policies, solo, switching
from switching.recovery_panel_analysis import statistics


class Sink:
    def __init__(self):
        self.rows = []

    def emit(self, row):
        self.rows.append(row)


class PanelTests(unittest.TestCase):
    def test_source_grid_has_three_shared_solos_and_two_pairs(self):
        for source in AGENTS:
            grid = branches(source)
            self.assertEqual(len(grid), 11)
            self.assertEqual(len({b.name for b in grid}), 11)
            self.assertEqual(sum(b.name.startswith("solo-") for b in grid), 3)
            self.assertTrue(all(source in b.roles for b in grid if b.name.startswith("k")))

    def test_non_02_pairs_route_actual_models_through_original_rollout(self):
        class Policy:
            def __init__(self, action):
                self.action = action

            def act(self, obs, epsilon):
                return self.action

        class Env:
            decisions = 250

            def status(self):
                return dict(lives=5, frames=4*self.decisions, termination_reason=None)

            def step(self, action):
                self.decisions += 1
                return None, 0, False, {}

        policies = {a: Policy(i) for i, a in enumerate(AGENTS)}
        for pair, expected in ((("seed0", "seed1"), [0, 1, 0]), (("seed1", "seed2"), [1, 2, 1])):
            branch = next(b for b in branches(pair[0]) if b.name == switching(pair, 1, pair[0]))
            sink = Sink()
            with patch.object(recovery_study, "ball_state", return_value=dict(present=True, absent=False, y=150)), \
                 patch.object(recovery_study, "observation_hash", return_value="hash"), \
                 patch.object(recovery_study, "serve_action", side_effect=lambda env, obs, policy, epsilon: (policy.act(obs, epsilon), False)):
                recovery_study.rollout(Env(), None, role_policies(policies, branch), branch.legacy,
                    dict(continuation_horizon=3, endpoint_horizon=2, epsilon=.001), BranchSink(sink, branch), "case", float("inf"))
            steps = [r for r in sink.rows if r["type"] == "step"]
            self.assertEqual([r["action"] for r in steps], expected)
            self.assertEqual([r["controller"] for r in steps], [actual_controller(branch, i) for i in range(3)])
            self.assertTrue(all(r["branch"] == branch.name for r in steps))

    def test_long_block_boundaries_reverse_each_pair_correctly(self):
        for pair in PAIRS:
            for start in pair:
                branch = next(b for b in branches(pair[0]) if b.name == switching(pair, 100, start))
                other = next(a for a in pair if a != start)
                self.assertEqual([actual_controller(branch, i) for i in (0, 99, 100, 199, 200)], [start, start, other, other, start])

    def fixtures(self, eligible=(3, 3, 3)):
        bank, rows = [], []
        config = dict(attempts_per_source=3, source_seed_bases=dict(zip(AGENTS, (130000, 131000, 132000))),
                      bootstrap_repetitions=100, bootstrap_seed=1)
        for s, source in enumerate(AGENTS):
            for i in range(3):
                row = dict(case_id=f"{source}-{i}", source=source, eligible=i < eligible[s],
                           environment_seed=config["source_seed_bases"][source]+i, large_gap=i%2 == 0)
                bank.append(row)
                if row["eligible"]:
                    outcomes = {}
                    for b in branches(source):
                        success = int(actual_controller(b, 0) == "seed1")
                        outcomes[b.name] = dict(success=success, outcome="rebound" if success else "miss", return_=success,
                            handoffs_before_resolution=int(b.name.startswith("k1-")), handoffs=int(b.name.startswith("k")))
                    rows.append(dict(row, outcomes=outcomes))
        return rows, bank, config

    def test_each_pair_uses_only_its_two_source_distributions(self):
        rows, bank, config = self.fixtures((1, 2, 3))
        report = statistics(rows, bank, config)
        self.assertEqual(report["pairs"]["seed0-seed1"]["primary"]["seed0"]["mean_delta"], .5)
        self.assertEqual(report["pairs"]["seed1-seed2"]["primary"]["seed1"]["mean_delta"], -.5)
        self.assertEqual(report["pairs"]["seed0-seed1"]["primary"]["seed0"]["counts"], {"seed0": 1, "seed1": 2})
        self.assertEqual(report["solo_source_receiver_matrices"]["seed2"]["seed1"]["states"], 3)

    def test_unequal_eligibility_does_not_change_source_weights(self):
        rows, bank, config = self.fixtures((1, 2, 3))
        for row in rows:
            for name, outcome in row["outcomes"].items():
                success = int(row["source"] == "seed0" and name.startswith("k1-"))
                outcome.update(success=success, outcome="rebound" if success else "miss")
        report = statistics(rows, bank, config)
        self.assertEqual(report["pairs"]["seed0-seed1"]["primary"]["seed0"]["mean_delta"], .5)
        self.assertEqual(report["pairs"]["seed0-seed2"]["primary"]["seed2"]["mean_delta"], .5)

    def test_one_resampling_matrix_per_source_is_shared_across_contrasts(self):
        rows, bank, config = self.fixtures()
        class CountingRng:
            def __init__(self):
                self.rng = np.random.default_rng(1)
                self.calls = 0

            def integers(self, *args):
                self.calls += 1
                return self.rng.integers(*args)
        rng = CountingRng()
        with patch("numpy.random.default_rng", return_value=rng):
            report = statistics(rows, bank, config)
        self.assertEqual(rng.calls, 3)
        self.assertEqual(sum(len(p["primary"]) for p in report["pairs"].values()), 6)

    def test_duplicate_missing_and_wrong_source_records_fail(self):
        rows, bank, config = self.fixtures()
        with self.assertRaises(ValueError):
            statistics(rows+rows[:1], bank, config)
        bad = copy.deepcopy(rows)
        del bad[0]["outcomes"][solo("seed1")]
        with self.assertRaises(ValueError):
            statistics(bad, bank, config)
        bad = copy.deepcopy(rows)
        bad[0]["environment_seed"] += 1
        with self.assertRaises(ValueError):
            statistics(bad, bank, config)

    def test_constant_sample_does_not_establish_population_benefit(self):
        rows, bank, config = self.fixtures()
        for row in rows:
            for name, outcome in row["outcomes"].items():
                success = int(name.startswith("k1-"))
                outcome.update(success=success, outcome="rebound" if success else "miss")
        report = statistics(rows, bank, config)
        self.assertFalse(any(p["higher_recovery_than_both_established"] for p in report["pairs"].values()))


if __name__ == "__main__":
    unittest.main()
