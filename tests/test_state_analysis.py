import json
import tempfile
import unittest
from pathlib import Path

from switching.state_analysis import disagreement_summary, prehandoff_features, state_summary, reproduce_summary, branch_behavior
from switching.study import file_hash


class StateAnalysisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = dict(agents=["seed0", "seed2"], bootstrap_repetitions=200, bootstrap_seed=2026,
            alpha=.05, recent_window=3, prefix_reward_boundaries=[25, 50, 100],
            reward_drought_boundaries=[10, 100], minimum_subgroup_episodes=10, state_features=["recent_reward"])

    def test_disagreement_bootstrap_clusters_entire_episodes(self) -> None:
        # An observation bootstrap would largely conceal the uncertainty between
        # a long fully-disagreeing trajectory and a short fully-agreeing one.
        rows = [dict(cohort="solo-calibration", source="seed0", source_episode="long",
                     greedy_actions={"seed0": 0, "seed2": 1}, disagree=True) for _ in range(10)]
        rows.append(dict(cohort="solo-calibration", source="seed0", source_episode="short",
                         greedy_actions={"seed0": 0, "seed2": 0}, disagree=False))
        result = disagreement_summary(rows, self.settings)[0]
        self.assertEqual(result["episodes"], 2)
        self.assertAlmostEqual(result["disagreement_rate"], 10 / 11)
        self.assertEqual(result["equal_episode_rate"], .5)
        self.assertEqual((result["ci_low"], result["ci_high"]), (0, 1))
        self.assertEqual(result["confusion_counts"][0], [1, 10, 0, 0])

    def test_state_features_use_only_prefix_and_correct_recent_window(self) -> None:
        prefix = [dict(lives=3 if i < 8 else 2, reward=5 if i == 8 else 0) for i in range(10)]
        features = prehandoff_features(prefix, 3, {"seed0": 0, "seed2": 1}, self.settings)
        self.assertEqual(features["prefix_reward_value"], 5)
        self.assertEqual(features["reward_drought_value"], 1)
        self.assertEqual(features["recent_reward"], "positive")
        self.assertEqual(features["recent_life_loss"], "yes")
        self.assertEqual(features["greedy_agreement"], "disagree")
        self.assertEqual(features["lives"], "2")
        self.assertEqual(features["lives_lost"], 1)
        quiet = prehandoff_features([dict(lives=2, reward=0)] * 100, 2,
                                    {"seed0": 0, "seed2": 0}, self.settings)
        self.assertEqual(quiet["reward_drought"], "100+")
        self.assertEqual(quiet["recent_life_loss"], "no")

    def test_subgroups_keep_paired_outcomes_and_directions_separate(self) -> None:
        cases = []
        for i in range(40):
            delta = 10 if i < 20 else -10
            cases.append(dict(source="seed0", target="seed2", source_episode=str(i), eligible=True,
                features={"recent_reward": "zero" if i < 20 else "positive"}, delta=delta,
                continue_return=20, handoff_return=20 + delta, continue_immediate_life_loss=False,
                handoff_immediate_life_loss=i >= 20, continue_immediate_termination=False,
                handoff_immediate_termination=False))
        cases.append(dict(source="seed0", target="seed2", source_episode="ineligible", eligible=False))
        result = state_summary(cases, self.settings)
        all_rows = next(r for r in result if r["feature"] == "all")
        self.assertEqual((all_rows["episodes"], all_rows["gains"], all_rows["losses"]), (40, 20, 20))
        for row in (r for r in result if r["feature"] == "recent_reward"):
            effect = 10 if row["value"] == "zero" else -10
            self.assertEqual((row["mean_delta"], row["ci_low"], row["ci_high"]), (effect, effect, effect))
            self.assertFalse(row["small_subgroup"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            state_summary(cases + cases[:1], self.settings)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            samples = [dict(cohort="handoff", source="seed0", source_episode=str(i),
                       greedy_actions={"seed0": 0, "seed2": i % 2}, disagree=bool(i % 2)) for i in range(4)]
            (root / "action-samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in samples))
            (root / "handoff-cases.jsonl").write_text("".join(json.dumps(r) + "\n" for r in cases))
            for name, value in (("disagreement.json", disagreement_summary(samples, self.settings)),
                                ("summary.json", result), ("settings.json", self.settings),
                                ("run.json", dict(status="complete", settings=self.settings))):
                (root / name).write_text(json.dumps(value))
            names = [p.name for p in root.iterdir()]
            (root / "bundle.json").write_text(json.dumps({"files_sha256": {name: file_hash(root / name) for name in names}}))
            self.assertEqual(reproduce_summary(root)["eligible_handoffs"], 40)
            (root / "summary.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "bundle changed"):
                reproduce_summary(root)

    def test_behavior_trace_treats_missing_fire_as_censored_not_zero_latency(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "analysis"
            output.mkdir()
            case = dict(episode_id="test", source="seed0", target="seed2", eligible=True,
                        features=dict(prefix_reward_value=0, stack_static="yes"),
                        delta=1, continue_return=0, handoff_return=1)
            (output / "handoff-cases.jsonl").write_text(json.dumps(case) + "\n")
            records = []
            for branch in ("continue", "handoff"):
                for decision in range(3):
                    records.append(dict(type="step", phase="continuation", condition="paired-seed0-seed2",
                        episode_id="test", branch=branch, decision=3 + decision, tau=3,
                        action=1 if branch == "handoff" and decision == 0 else 0,
                        reward=1 if branch == "handoff" and decision == 1 else 0))
            (root / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
            (output / "run.json").write_text(json.dumps(dict(input_records_sha256=dict(directional=file_hash(root / "records.jsonl")))))
            result = branch_behavior(output, root)[0]
            self.assertEqual(result["continue_fire_observed"], 0)
            self.assertIsNone(result["continue_fire_median_if_observed"])
            self.assertEqual(result["handoff_fire_median_if_observed"], 1)
            self.assertEqual(result["handoff_reward_median_if_observed"], 2)
            self.assertEqual(result["handoff_reward_within_100"], 1)


if __name__ == "__main__":
    unittest.main()
