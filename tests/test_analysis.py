import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

from switching.analysis import clustered_mean_ci, diagnostics, select_checkpoints, summarize
from switching.config import Checkpoint, Condition, EpisodeSeed, Experiment
from switching.runner import EvaluationRunner
from switching.runner import JsonlSink
from switching.videos import examples
from switching.analysis import read_records
from tests.fixtures import Game, MemorySink, Policy


class AnalysisTests(unittest.TestCase):
    def test_saved_trace_analysis_can_retain_only_episode_records(self) -> None:
        exp = Experiment("Breakout", "pilot", (EpisodeSeed(0, 1, 2),),
                         (Condition("solo", "solo", ("a",)),), epsilon=0)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            sink = JsonlSink(path)
            try:
                EvaluationRunner(Game, {"a": Policy(1)}, sink).run(exp)
            finally:
                sink.close()
            rows = read_records([path], kinds={"episode"})
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["return_"], 60)
            self.assertEqual(summarize(rows)[0]["mean"], 60)

    def test_example_selection_keeps_reused_policy_names_in_separate_checkpoint_sets(self) -> None:
        exp = Experiment("Breakout", "pilot", (EpisodeSeed(7, 8, 9),),
                         (Condition("pair", "paired", ("a", "b")),), tau=3, horizon=4, epsilon=0)
        sink = MemorySink({"checkpoint_set_sha256": "first"})
        runner = EvaluationRunner(Game, {"a": Policy(1), "b": Policy(0)}, sink)
        runner.run(exp)
        sink.metadata = {"checkpoint_set_sha256": "second"}
        runner.run(exp)
        selected = examples(sink.records)
        self.assertEqual(len(selected), 2)
        self.assertEqual({r["checkpoint_set_sha256"] for r in selected}, {"first", "second"})

    def test_visitation_references_exclude_other_checkpoint_contents(self) -> None:
        seeds = (EpisodeSeed(0, 1, 2),)
        sink = MemorySink({"checkpoint_hashes": {"a": "a", "b": "old"}})
        policies = {"a": Policy(1), "b": Policy(0)}
        EvaluationRunner(Game, policies, sink, lambda x: [0.0]).run(
            Experiment("Breakout", "calibration", seeds, (Condition("solo", "solo", ("b",)),), observation_stride=1))
        sink.metadata = {"checkpoint_hashes": {"a": "a", "b": "new"}}
        EvaluationRunner(Game, policies, sink, lambda x: [0.0]).run(
            Experiment("Breakout", "pilot", seeds, (Condition("pair", "paired", ("a", "b")),),
                       observation_stride=10, tau=3, horizon=4))
        mismatch = [r for r in diagnostics(sink.records) if r["metric"] == "visitation_mismatch"][0]
        self.assertEqual(mismatch["reference_observations"], 0)
        self.assertIsNone(mismatch["value"])
        self.assertIn("config_sha256", mismatch)

    def test_selection_rejects_evidence_from_replaced_checkpoints(self) -> None:
        candidates = {name: Checkpoint(name, "Breakout", seed, "unused", "current", "unused")
                      for name, seed in (("a", 0), ("b", 1))}
        exp = Experiment("Breakout", "calibration", (EpisodeSeed(0, 1, 2),),
                         tuple(Condition(name, "solo", (name,)) for name in candidates))
        sink = MemorySink({"checkpoint_hashes": {name: "old" for name in candidates}})
        EvaluationRunner(Game, {name: Policy(1) for name in candidates}, sink).run(exp)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            select_checkpoints(sink.records, candidates, 100, 0.1, 0, minimum_episodes=1)

    def test_source_episode_clusters_prevent_false_precision_from_duplicate_snapshots(self) -> None:
        interval = clustered_mean_ci([("episode0", 0.0)] * 10 + [("episode1", 100.0)], repetitions=200)
        self.assertEqual(interval["source_episodes"], 2)
        self.assertEqual(interval["observations"], 11)
        self.assertEqual(interval["ci_low"], 0)
        self.assertEqual(interval["ci_high"], 100)

    def test_saved_runner_results_support_selection_and_reject_final_leakage(self) -> None:
        candidates = {name: Checkpoint(name, "Breakout", seed, "unused", "unused", "unused")
                      for name, seed in (("a", 0), ("b", 1))}
        exp = Experiment("Breakout", "calibration", (EpisodeSeed(0, 1, 2), EpisodeSeed(3, 4, 5)),
                         tuple(Condition(name, "solo", (name,)) for name in candidates))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            sink = JsonlSink(path, metadata={"checkpoint_hashes": {k: v.sha256 for k, v in candidates.items()}})
            try:
                EvaluationRunner(Game, {name: Policy(1) for name in candidates}, sink).run(exp)
            finally:
                sink.close()
            rows = read_records([path])
            self.assertEqual(len(summarize(rows, repetitions=200)), 2)
            with self.assertRaisesRegex(ValueError, "Final evaluation"):
                select_checkpoints([dict(row, split="final") for row in rows], candidates, 100, 0.1, 0)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                summarize(rows + rows)

    def test_no_match_is_reported_without_relaxing_margin(self) -> None:
        candidates = {name: Checkpoint(name, "Breakout", seed, "unused", "unused", "unused")
                      for name, seed in (("a", 0), ("b", 1))}
        exp = Experiment("Breakout", "calibration", (EpisodeSeed(0, 1, 2),),
                         tuple(Condition(name, "solo", (name,)) for name in candidates), epsilon=0)
        sink = MemorySink({"checkpoint_hashes": {k: v.sha256 for k, v in candidates.items()}})
        EvaluationRunner(Game, {"a": Policy(1), "b": Policy(0)}, sink).run(exp)
        selection = select_checkpoints(sink.records, candidates, 100, 0.1, -100, minimum_episodes=1, epsilon=0)
        self.assertEqual(selection["selection_outcome"], "no_suitable_pair")
        self.assertEqual(selection["selected_agents"], [])

    def test_visitation_mismatch_uses_calibration_solo_only(self) -> None:
        seeds = (EpisodeSeed(0, 1, 2),)
        sink = MemorySink()
        policies = {"a": Policy(1), "b": Policy(0)}
        EvaluationRunner(Game, policies, sink, lambda x: [float(x[-1])]).run(
            Experiment("Breakout", "calibration", seeds, (Condition("solo", "solo", ("b",)),),
                       observation_stride=1))
        EvaluationRunner(Game, policies, sink, lambda x: [float(x[-1])]).run(
            Experiment("Breakout", "pilot", seeds, (Condition("pair", "paired", ("a", "b")),),
                       observation_stride=10, tau=3, horizon=4))
        mismatch = [r for r in diagnostics(sink.records) if r["metric"] == "visitation_mismatch"]
        self.assertEqual(len(mismatch), 1)
        self.assertEqual(mismatch[0]["reference_observations"], 12)
        self.assertGreater(mismatch[0]["value"], 0)

    def test_selection_counts_only_one_checkpoint_per_training_run(self) -> None:
        candidates = {name: Checkpoint(name, "Breakout", seed, "unused", "unused", "unused")
                      for name, seed in (("a-early", 0), ("a-final", 0), ("b", 1), ("c", 2))}
        exp = Experiment("Breakout", "calibration", (EpisodeSeed(0, 1, 2), EpisodeSeed(3, 4, 5)),
                         tuple(Condition(name, "solo", (name,)) for name in candidates))
        sink = MemorySink({"checkpoint_hashes": {k: v.sha256 for k, v in candidates.items()}})
        EvaluationRunner(Game, {name: Policy(1) for name in candidates}, sink).run(exp)
        selection = select_checkpoints(sink.records, candidates, reference=100,
                                       matching_fraction=0.1, minimum_score=0, minimum_episodes=2)
        chosen = selection["selected_agents"]
        self.assertEqual(len(chosen), 3)
        self.assertEqual({candidates[name].training_seed for name in chosen}, {0, 1, 2})
        self.assertEqual(len(selection["approximately_score_matched_pairs"]), 3)


if __name__ == "__main__":
    unittest.main()
