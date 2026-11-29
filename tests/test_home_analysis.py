import copy
import unittest

from switching.home_analysis import home_statistics, score_band


def fixture():
    bank, pairs = [], []
    for source, target in (("seed0", "seed2"), ("seed2", "seed0")):
        for i in range(12):
            case = f"{source}-{i}"
            bank.append(dict(case_id=case, source=source, target=target, source_episode=case,
                eligible=True, context="active_no_recent_reward", prefix_reward=30, status=dict(lives=3)))
            # Large state-level return variation cancels only in the properly paired contrast.
            own = 100 * i
            other = own - (10 if source == "seed0" else 20)
            pairs.append(dict(case_id=case, source=source, target=target, source_episode=case,
                stage="natural", category="active_no_recent_reward", continue_return=own,
                handoff_return=other, delta=other - own))
    return bank, pairs


class HomeAnalysisTests(unittest.TestCase):
    def test_home_sign_pairing_and_common_weights(self):
        bank, pairs = fixture()
        result = home_statistics(bank, pairs, repetitions=100)
        estimates = [r for r in result["summary"] if r["comparison"] == "all_classified_natural"]
        self.assertEqual([r["home_advantage"] for r in estimates], [10, 20])
        self.assertEqual([r["ci_low"] for r in estimates], [10, 20])
        self.assertEqual([r["ci_high"] for r in estimates], [10, 20])
        self.assertTrue(all(r["inference_supported"] for r in result["standardized"]))
        self.assertEqual(result["family_size"], 14)

    def test_category_agreement_alone_is_not_progress_overlap(self):
        bank, pairs = fixture()
        for state in bank:
            if state["source"] == "seed0":
                state["prefix_reward"] = 5
        result = home_statistics(bank, pairs, repetitions=100)
        self.assertEqual(result["matched_strata"], [])
        self.assertTrue(all(r["home_advantage"] is None for r in result["standardized"]))

    def test_single_episode_stratum_has_no_inferential_interval(self):
        bank, pairs = fixture()
        selected = {"seed0-0", "seed2-0"}
        result = home_statistics([r for r in bank if r["case_id"] in selected],
            [r for r in pairs if r["case_id"] in selected], repetitions=100)
        self.assertTrue(all(r["ci_low"] is None for r in result["standardized"]))
        self.assertTrue(all(not r["inference_supported"] for r in result["standardized"]))

    def test_rejects_broken_pair_identity_sign_and_coverage(self):
        bank, pairs = fixture()
        for field, value in (("source_episode", "different"), ("delta", 999), ("category", "waiting_launch")):
            changed = copy.deepcopy(pairs)
            changed[0][field] = value
            with self.assertRaises(ValueError):
                home_statistics(bank, changed, repetitions=100)
        for changed in (pairs[:-1], pairs + pairs[:1]):
            with self.assertRaises(ValueError):
                home_statistics(bank, changed, repetitions=100)

    def test_score_band_boundaries(self):
        self.assertEqual([score_band(x) for x in (0, 24, 25, 49, 50, 99, 100)],
                         ["<25", "<25", "25-49", "25-49", "50-99", "50-99", "100+"])
