import copy
import unittest

from switching.equivalence_analysis import equivalence_statistics, equivalence_verdict, planned_count
from switching.equivalence_study import serve_action


def pairs():
    return [dict(source=source, source_episode=f"{source}-{i}", delta=difference,
        returns={"seed0": i * 100 + difference, "seed2": i * 100})
        for source, difference in (("seed0", 2), ("seed2", 4)) for i in range(6)]


class EquivalenceTests(unittest.TestCase):
    def test_paired_noise_cancels_and_strata_receive_equal_weights(self):
        rows = pairs()
        result = equivalence_statistics(rows, repetitions=100)
        self.assertEqual((result["mean_delta"], result["ci_low"], result["ci_high"]), (3, 3, 3))
        self.assertEqual(result["verdict"], "equivalent_within_margin")
        self.assertEqual(equivalence_statistics(rows[:6] + rows[6:8], repetitions=100)["mean_delta"], 3)

    def test_zero_difference_is_not_required_and_boundaries_do_not_pass(self):
        self.assertEqual(equivalence_verdict(-9, 9, 10), "equivalent_within_margin")
        self.assertEqual(equivalence_verdict(1, 3, 10), "equivalent_within_margin")
        self.assertEqual(equivalence_verdict(-10, 9, 10), "inconclusive")
        self.assertEqual(equivalence_verdict(11, 20, 10), "difference_beyond_margin")
        self.assertEqual(equivalence_verdict(-12, 12, 10), "inconclusive")

    def test_aggregate_equivalence_can_hide_source_specific_failure(self):
        rows = pairs()
        for row in rows:
            row["delta"] = 20 if row["source"] == "seed0" else -20
            row["returns"]["seed0"] = row["returns"]["seed2"] + row["delta"]
        result = equivalence_statistics(rows, repetitions=100)
        self.assertEqual(result["verdict"], "equivalent_within_margin")
        self.assertTrue(all(r["verdict"] == "difference_beyond_margin" for r in result["source_results"]))

    def test_planning_does_not_use_pilot_mean(self):
        rows = pairs()
        for i, row in enumerate(rows):
            row["delta"] += 20 * (i % 6)
        first = planned_count(rows, len(rows))
        shifted = copy.deepcopy(rows)
        for row in shifted:
            row["delta"] += 10000
        self.assertEqual(planned_count(shifted, len(shifted)), first)
        self.assertTrue(200 <= first["final_attempts"] <= 600)
        self.assertEqual(first["final_attempts"] % 20, 0)

    def test_duplicate_episode_and_wrong_sign_are_rejected(self):
        rows = pairs()
        with self.assertRaises(ValueError):
            equivalence_statistics(rows + rows[:1], repetitions=100)
        rows[0]["delta"] = -100
        with self.assertRaises(ValueError):
            equivalence_statistics(rows, repetitions=100)

    def test_serve_rule_is_independent_of_policy_and_queries_only_when_active(self):
        class Env:
            def __init__(self):
                self.wrapped = type("W", (), {"ale": self})()
                self.y = 0
            def getRAM(self):
                ram = [0] * 128
                ram[101] = self.y
                return ram
        class Policy:
            calls = 0
            def act(self, obs, epsilon):
                self.calls += 1
                return 3
        env, policy = Env(), Policy()
        self.assertEqual(serve_action(env, None, policy, .001), (1, True))
        self.assertEqual(policy.calls, 0)
        env.y = 100
        self.assertEqual(serve_action(env, None, policy, .001), (3, False))
        self.assertEqual(policy.calls, 1)
