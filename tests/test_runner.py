import unittest

from switching.analysis import summarize

from switching.config import Condition, EpisodeSeed, Experiment
from switching.runner import EvaluationRunner
from tests.fixtures import Game, MemorySink, Policy


class RunnerTests(unittest.TestCase):
    def test_self_switch_validation_compares_with_uninterrupted_policy_control(self) -> None:
        exp = Experiment("Breakout", "pilot", (EpisodeSeed(7, 8, 9),),
                         (Condition("solo", "solo", ("a",)),), epsilon=0.6)
        report = EvaluationRunner(Game, {"a": Policy(1), "copy": Policy(1)}, MemorySink()).verify_self_switch(
            exp, "a", "copy", interval=3, horizon=4)
        self.assertTrue(report["passed"])
        self.assertEqual(report["compared_decisions"], 7)
        with self.assertRaisesRegex(RuntimeError, "Uninterrupted"):
            EvaluationRunner(Game, {"a": Policy(1), "bad-copy": Policy(0)}, MemorySink()).verify_self_switch(
                exp, "a", "bad-copy", interval=3, horizon=4)

    def test_repeatably_wrong_restore_cannot_pass_against_untouched_continuation(self) -> None:
        class AlwaysZeros(Game):
            def restore(self, state):
                super().restore(state)
                self.history = [0, 0, 0, 0]

        with self.assertRaisesRegex(RuntimeError, "diverged"):
            EvaluationRunner(AlwaysZeros, {}, MemorySink()).verify_replay(7, 8, [1, 1, 1], [0])

    def test_directional_paired_effect_uses_raw_rewards_and_common_start(self) -> None:
        sink = MemorySink()
        exp = Experiment("Breakout", "pilot", (EpisodeSeed(7, 8, 9),),
                         (Condition("a-b", "paired", ("a", "b")),),
                         epsilon=0, tau=3, horizon=4)
        result = EvaluationRunner(Game, {"a": Policy(1), "b": Policy(0)}, sink).run(exp)[0]
        self.assertEqual(result["continue_return"], 20)
        self.assertEqual(result["handoff_return"], -1)
        self.assertEqual(result["delta"], -21)
        steps = [r for r in sink.records if r["type"] == "step" and r["phase"] == "continuation"]
        self.assertEqual([r["frames"] for r in steps], [16, 20, 24, 28] * 2)

    def test_identical_copy_matches_solo_and_paired_trajectories_with_exploration(self) -> None:
        sink = MemorySink()
        exp = Experiment("Breakout", "pilot", (EpisodeSeed(7, 8, 9),), (
            Condition("solo", "solo", ("a",)),
            Condition("self", "single", ("a", "copy"), interval=3),
            Condition("paired", "paired", ("a", "copy"))), epsilon=0.6, tau=3, horizon=7)
        results = EvaluationRunner(Game, {"a": Policy(1), "copy": Policy(1)}, sink).run(exp)
        self.assertEqual(results[0]["return_"], results[1]["return_"])
        self.assertEqual(results[2]["delta"], 0)
        trajectories = {}
        for condition in ("solo", "self"):
            trajectories[condition] = [(r["action"], r["reward"], r["observation_sha256"], r["frames"])
                                       for r in sink.records if r["type"] == "step" and r["condition"] == condition]
        self.assertEqual(trajectories["solo"], trajectories["self"])
        continuation = [r for r in sink.records if r["type"] == "step" and r["phase"] == "continuation"]
        self.assertEqual([(r["action"], r["observation_sha256"]) for r in continuation[:7]],
                         [(r["action"], r["observation_sha256"]) for r in continuation[7:]])

    def test_periodic_and_single_boundaries_and_balanced_starts(self) -> None:
        for kind, interval, expected in (("periodic", 1, "abababababab"),
                                         ("periodic", 3, "aaabbbaaabbb"),
                                         ("single", 3, "aaabbbbbbbbb")):
            with self.subTest(kind=kind, interval=interval):
                sink = MemorySink()
                exp = Experiment("Breakout", "pilot", (EpisodeSeed(1, 2, 3),),
                                 (Condition("schedule", kind, ("a", "b"), interval, True),))
                EvaluationRunner(Game, {"a": Policy(1), "b": Policy(0)}, sink).run(exp)
                steps = [r["controller"] for r in sink.records if r["type"] == "step"]
                self.assertEqual("".join(steps[:12]), expected)
                self.assertEqual("".join(steps[12:]), expected.translate(str.maketrans("ab", "ba")))

    def test_random_switches_are_reproducible_and_frequency_matched(self) -> None:
        exp = Experiment("Breakout", "pilot", (EpisodeSeed(1, 2, 3),),
                         (Condition("random", "random", ("a", "b"), 10),), trace=False)
        first = EvaluationRunner(lambda seed: Game(seed, 10000), {"a": Policy(1), "b": Policy(0)},
                                 MemorySink()).run(exp)[0]
        second = EvaluationRunner(lambda seed: Game(seed, 10000), {"a": Policy(1), "b": Policy(0)},
                                  MemorySink()).run(exp)[0]
        self.assertEqual(first["handoffs"], second["handoffs"])
        self.assertEqual(first["return_"], second["return_"])
        self.assertGreater(first["handoffs"], 850)
        self.assertLess(first["handoffs"], 1150)

    def test_eligibility_and_early_continuation_end_are_reported(self) -> None:
        exp = Experiment("Breakout", "pilot", (EpisodeSeed(1, 2, 3), EpisodeSeed(4, 5, 6)),
                         (Condition("pair", "paired", ("a", "b")),), tau=3, horizon=100)
        sink = MemorySink()
        results = EvaluationRunner(lambda seed: Game(seed, 3 if seed == 1 else 8),
                                   {"a": Policy(1), "b": Policy(0)}, sink).run(exp)
        self.assertFalse(results[0]["eligible"])
        self.assertEqual(results[1]["continue_decisions"], 5)
        summary = summarize(sink.records)[0]
        self.assertEqual(summary["eligibility_rate"], 0.5)
        self.assertEqual(summary["source_episodes"], 1)
        self.assertIsNone(summary["ci_low"])

    def test_solo_returns_are_unclipped_and_clipped_wrappers_fail(self) -> None:
        exp = Experiment("Breakout", "pilot", (EpisodeSeed(0, 2, 3),),
                         (Condition("solo", "solo", ("a",)),), epsilon=0)
        result = EvaluationRunner(Game, {"a": Policy(1)}, MemorySink()).run(exp)[0]
        self.assertEqual(result["return_"], 60)

        class ClippedGame(Game):
            def step(self, action):
                obs, reward, done, info = super().step(action)
                return obs, max(-1, min(1, reward)), done, info

        with self.assertRaisesRegex(ValueError, "clipped"):
            EvaluationRunner(ClippedGame, {"a": Policy(1)}, MemorySink()).run(exp)

    def test_snapshot_without_history_is_detected_by_replay(self) -> None:
        class BrokenSnapshot(Game):
            def restore(self, state):
                history = self.history
                super().restore(state)
                self.history = history

        with self.assertRaisesRegex(RuntimeError, "diverged"):
            EvaluationRunner(BrokenSnapshot, {}, MemorySink()).verify_replay(7, 8, [1, 0, 1], [0, 1])

    def test_snapshot_replay_repeats_actions_rewards_history_and_clock(self) -> None:
        report = EvaluationRunner(Game, {"a": Policy(1)}, MemorySink()).verify_replay(
            environment_seed=7, exploration_seed=8, prefix_actions=[1, 0, 1],
            replay_actions=[0, 1, 1, 0, 1])
        self.assertTrue(report["passed"])
        self.assertEqual(report["compared_decisions"], 5)

    def test_solo_result_identifies_checkpoint_independently_of_condition_name(self) -> None:
        config = Experiment("Breakout", "calibration", (EpisodeSeed(1, 2, 3),),
                            (Condition("baseline", "solo", ("checkpoint-seed0",)),))
        result = EvaluationRunner(Game, {"checkpoint-seed0": Policy(1)}, MemorySink()).run(config)[0]
        self.assertEqual(result["controller"], "checkpoint-seed0")

    def test_paired_handoff_captures_actual_handoff_observation_off_sampling_grid(self) -> None:
        sink = MemorySink()
        config = Experiment("Breakout", "pilot", (EpisodeSeed(7, 8, 9),),
                            (Condition("a-to-b", "paired", ("a", "b")),),
                            tau=3, horizon=4, observation_stride=10)
        results = EvaluationRunner(Game, {"a": Policy(1), "b": Policy(0)}, sink,
                                   lambda observation: [float(x) for x in observation]).run(config)
        self.assertEqual(len(results), 1)
        handoff = [r for r in sink.records if r.get("handoff_observation")]
        self.assertEqual(len(handoff), 1)
        self.assertEqual(handoff[0]["decision"], 3)
        self.assertEqual(handoff[0]["target"], "b")
        self.assertEqual(len(handoff[0]["features"]), 4)


if __name__ == "__main__":
    unittest.main()
