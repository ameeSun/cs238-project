import copy
import unittest

from switching.recovery_study import BRANCHES, controller, crossing, recovery_outcome, statistics


def ball(y, present=True, absent=False):
    return dict(y=y, present=present, absent=absent)


class RecoveryTests(unittest.TestCase):
    def test_controller_boundaries_and_starting_orders(self):
        self.assertEqual([controller("k100-start0", t) for t in (0, 99, 100, 199, 200)],
                         ["seed0", "seed0", "seed2", "seed2", "seed0"])
        self.assertEqual([controller("k1-start2", t) for t in range(4)], ["seed2", "seed0", "seed2", "seed0"])
        self.assertEqual(controller("solo2", 300), "seed2")

    def test_only_descending_same_life_crossings_qualify(self):
        self.assertTrue(crossing(ball(139), ball(140), True, 140))
        self.assertFalse(crossing(ball(145), ball(140), True, 140))
        self.assertFalse(crossing(ball(139), ball(145), False, 140))
        self.assertFalse(crossing(ball(139, False), ball(145), True, 140))

    def test_rebound_miss_and_uncertain_ball_visibility(self):
        self.assertEqual(recovery_outcome(ball(180), ball(150), 5, 5, False), "rebound")
        self.assertEqual(recovery_outcome(ball(180), ball(9, False, True), 5, 5, False), "miss")
        self.assertEqual(recovery_outcome(ball(180), ball(150), 5, 4, False), "miss")
        self.assertEqual(recovery_outcome(ball(180), ball(150), 5, 5, True), "miss")
        self.assertIsNone(recovery_outcome(ball(180), ball(150, False), 5, 5, False))
        self.assertIsNone(recovery_outcome(ball(110), ball(90), 5, 5, False))

    def rows(self):
        result = []
        for source, n in (("seed0", 2), ("seed2", 6)):
            for i in range(n):
                # Deliberately imbalanced source counts; each source gets half the estimand weight.
                success = int(source == "seed0")
                outcomes = {b: dict(success=success if b.startswith("k1-") else 0,
                                   return_=success, outcome="rebound" if success else "miss",
                                   handoffs_before_resolution=int(b.startswith("k1-")), handoffs=int(b.startswith("k")))
                            for b in BRANCHES}
                result.append(dict(case_id=f"{source}-{i}", source=source, eligible=True, large_gap=i%2 == 0, outcomes=outcomes))
        return result

    def test_sources_weight_equally_and_orientations_remain_paired(self):
        rows = self.rows()
        report = statistics(rows, rows, dict(bootstrap_seed=1, bootstrap_repetitions=100))
        self.assertEqual(report["primary"]["solo0"]["mean_delta"], .5)
        self.assertEqual(report["primary"]["solo0"]["source_episode_counts"], [2, 6])
        self.assertEqual(report["verdict"], "higher_recovery_than_both_solos_not_established")

    def test_duplicate_or_missing_branches_fail(self):
        rows = self.rows()
        config = dict(bootstrap_seed=1, bootstrap_repetitions=100)
        with self.assertRaises(ValueError):
            statistics(rows+rows[:1], rows, config)
        bad = copy.deepcopy(rows)
        del bad[0]["outcomes"]["k1-start0"]
        with self.assertRaises(ValueError):
            statistics(bad, rows, config)

    def test_unresolved_cases_stay_in_denominator(self):
        rows = self.rows()
        for row in rows:
            for outcome in row["outcomes"].values():
                outcome.update(success=0, outcome="unresolved")
        report = statistics(rows, rows, dict(bootstrap_seed=1, bootstrap_repetitions=100))
        self.assertEqual(report["descriptive"]["all"]["branches"]["solo0"]["states"], 8)
        self.assertEqual(report["descriptive"]["all"]["branches"]["solo0"]["unresolved"], 8)
        self.assertEqual(report["descriptive"]["all"]["branches"]["solo0"]["success_rate"], 0)
