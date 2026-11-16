"""Configuration-to-runner workflow checks; no ROM or checkpoint download."""

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from switching.cli import main
from switching.config import Condition, EpisodeSeed, Experiment
from switching.runner import EvaluationRunner, JsonlSink
from switching.study import file_hash
from switching.snapshots import RESTORE_METHOD
from tests.fixtures import Game, MemorySink, Policy


class WorkflowTests(unittest.TestCase):
    def test_directional_scope_freezes_without_claiming_score_matching(self) -> None:
        exp = Experiment("Breakout", "final", (EpisodeSeed(10, 20, 30),),
                         (Condition("pair", "paired", ("a", "b")),), tau=3, horizon=4)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = {"checkpoints": [{"identity": identity, "training_seed": seed,
                "game": "Breakout", "path": "synthetic-weight", "sha256": "0" * 64,
                "source": "synthetic-workflow-fixture"} for identity, seed in (("a", 0), ("b", 1))]}
            (root / "manifest.json").write_text(json.dumps(manifest))
            (root / "final.json").write_text(json.dumps(asdict(exp)))
            selection = {"selected_agents": ["a", "b"], "calibration_environment_seeds": [0],
                         "checkpoint_manifest_sha256": file_hash(root / "manifest.json"),
                         "selection_basis": "all existing agents; score matching not asserted",
                         "score_matching_asserted": False}
            (root / "selection.json").write_text(json.dumps(selection))
            validation = {"passed": True, "uninterrupted_reference": True, "snapshot_restore_method": RESTORE_METHOD,
                "dependencies": {"compatible": True}, "environment": {"game": "Breakout", "max_frames": 108000},
                "checkpoint_hashes": {name: "0" * 64 for name in ("a", "b")}, "validated_epsilons": [0.001]}
            (root / "validation.json").write_text(json.dumps(validation))
            main(["freeze", "--scope", "directional-handoff", "--manifest", str(root / "manifest.json"),
                  "--selection", str(root / "selection.json"), "--validation", str(root / "validation.json"),
                  "--configs", str(root / "final.json"), "--max-seconds", "100", "--max-bytes", "100000",
                  "--output", str(root / "plan.json")])
            plan = json.loads((root / "plan.json").read_text())
            self.assertEqual(plan["scope"], "directional-handoff")
            self.assertIsNone(plan["practical_loss"])
            self.assertIsNone(plan["target_ci_half_width"])
            results = root / "run"
            results.mkdir()
            sink = JsonlSink(results / "records.jsonl", metadata={
                "checkpoint_set_sha256": "fixture", "environment_sha256": "fixture"})
            try:
                EvaluationRunner(Game, {"a": Policy(1), "b": Policy(0)}, sink).run(exp)
            finally:
                sink.close()
            (results / "run.json").write_text(json.dumps({"status": "complete", "plan": plan,
                "records_sha256": file_hash(results / "records.jsonl"), "configuration": asdict(exp),
                "configuration_sha256": exp.digest(), "checkpoint_set_sha256": "fixture",
                "environment_sha256": "fixture"}))
            main(["analyze", "--records", str(results / "records.jsonl"),
                  "--output", str(root / "analysis")])
            summary = json.loads((root / "analysis" / "summary.json").read_text())[0]
            self.assertIsNone(summary["practical_loss"])
            self.assertIn("interval_vs_zero", summary)
            self.assertNotIn("interval_vs_negative_practical_loss", summary)

    def test_freezing_pair_fallback_ignores_aliases_for_unselected_third_agent(self) -> None:
        exp = Experiment("Breakout", "final", (EpisodeSeed(10, 20, 30),),
                         (Condition("pair", "paired", ("a", "b")),))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = {"checkpoints": [{"identity": identity, "training_seed": seed,
                "game": "Breakout", "path": "synthetic-weight", "sha256": "0" * 64,
                "source": "synthetic-workflow-fixture"} for identity, seed in (("a", 0), ("b", 1), ("c", 2))],
                "identical_policy_aliases": {"a-copy": "a", "b-copy": "b", "c-copy": "c"}}
            (root / "manifest.json").write_text(json.dumps(manifest))
            (root / "final.json").write_text(json.dumps(asdict(exp)))
            selection = {"selected_agents": ["a", "b"], "calibration_environment_seeds": [0],
                         "checkpoint_manifest_sha256": file_hash(root / "manifest.json")}
            (root / "selection.json").write_text(json.dumps(selection))
            validation = {"passed": True, "uninterrupted_reference": True, "snapshot_restore_method": RESTORE_METHOD,
                "dependencies": {"compatible": True}, "environment": {"game": "Breakout", "max_frames": 108000},
                "checkpoint_hashes": {name: "0" * 64 for name in ("a", "b", "a-copy", "b-copy")},
                "validated_epsilons": [0.001]}
            (root / "validation.json").write_text(json.dumps(validation))
            main(["freeze", "--manifest", str(root / "manifest.json"), "--selection", str(root / "selection.json"),
                  "--validation", str(root / "validation.json"), "--configs", str(root / "final.json"),
                  "--practical-loss", "5", "--target-ci", "10", "--max-seconds", "100", "--max-bytes", "100000",
                  "--output", str(root / "plan.json")])
            plan = json.loads((root / "plan.json").read_text())
            self.assertEqual(plan["identical_policy_aliases"], {"a-copy": "a", "b-copy": "b"})

    def test_runner_configuration_rejects_string_boolean_flags(self) -> None:
        with self.assertRaisesRegex(ValueError, "trace.*boolean"):
            exp = Experiment.from_dict({"game": "Breakout", "split": "pilot", "trace": "false",
                "seeds": [{"environment": 1, "exploration": 2, "schedule": 3}],
                "conditions": [{"name": "a", "kind": "solo", "agents": ["a"]}]})
            EvaluationRunner(Game, {"a": Policy(1)}, MemorySink()).run(exp)

    def test_final_command_requires_frozen_plan_before_loading_weights(self) -> None:
        exp = Experiment("Breakout", "final", (EpisodeSeed(10, 20, 30),),
                         (Condition("solo", "solo", ("a",)),))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "final.json").write_text(json.dumps(asdict(exp)))
            with self.assertRaisesRegex(SystemExit, "Final runs require"):
                main(["run", "--config", str(root / "final.json"), "--manifest", "missing.json",
                      "--output", str(root / "output")])
            self.assertFalse((root / "output").exists())

    def test_final_command_rejects_calibration_seed_overlap(self) -> None:
        exp = Experiment("Breakout", "final", (EpisodeSeed(10, 20, 30),),
                         (Condition("pair", "paired", ("a", "b")),))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "final.json").write_text(json.dumps(asdict(exp)))
            manifest = {"checkpoints": [{"identity": identity, "training_seed": seed,
                "game": "Breakout", "path": "not-a-real-weight", "sha256": "0" * 64,
                "source": "synthetic-workflow-fixture"} for identity, seed in (("a", 0), ("b", 1))]}
            (root / "manifest.json").write_text(json.dumps(manifest))
            (root / "validation.json").write_text(json.dumps({"passed": False}))
            plan = {"experiment_sha256": [exp.digest()], "game": "Breakout",
                    "selection": {"calibration_environment_seeds": [10], "selected_agents": ["a", "b"]},
                    "checkpoint_manifest_sha256": file_hash(root / "manifest.json"),
                    "validation_sha256": file_hash(root / "validation.json")}
            (root / "plan.json").write_text(json.dumps(plan))
            with self.assertRaisesRegex(SystemExit, "Calibration and final environment seeds overlap"):
                main(["run", "--config", str(root / "final.json"), "--manifest", str(root / "manifest.json"),
                      "--plan", str(root / "plan.json"), "--validation", str(root / "validation.json"),
                      "--output", str(root / "output")])
            self.assertFalse((root / "output").exists())

    def test_deadline_and_trace_budget_abort_instead_of_summarizing_partial_data(self) -> None:
        exp = Experiment("Breakout", "pilot", (EpisodeSeed(1, 2, 3),),
                         (Condition("solo", "solo", ("a",)),))
        sink = MemorySink()
        with self.assertRaisesRegex(RuntimeError, "elapsed-runtime"):
            EvaluationRunner(Game, {"a": Policy(1)}, sink, deadline=0).run(exp)
        self.assertFalse(any(row["type"] == "episode" for row in sink.records))
        with tempfile.TemporaryDirectory() as directory:
            output = JsonlSink(Path(directory) / "records.jsonl", max_bytes=10)
            try:
                with self.assertRaisesRegex(RuntimeError, "storage budget"):
                    EvaluationRunner(Game, {"a": Policy(1)}, output).run(exp)
            finally:
                output.close()


if __name__ == "__main__":
    unittest.main()
