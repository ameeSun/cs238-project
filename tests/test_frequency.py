import copy
import hashlib
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from switching.config import Checkpoint, Condition, Experiment
from switching.cli import main
from switching.frequency import audit_run, frequency_statistics, make_grid, score_matching
from switching.runner import EvaluationRunner, JsonlSink
from switching.study import file_hash, validate_plan
from switching.snapshots import RESTORE_METHOD
from tests.fixtures import Game, Policy


class FrequencyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = dict(agents=["a", "b"], schedule_kinds=["periodic"], intervals=[1, 10, 100, 1000],
                             bootstrap_seed=2026, bootstrap_repetitions=200, alpha=0.05)

    def test_seed_pairing_and_balanced_orientations_preserve_exact_contrasts(self) -> None:
        exp = make_grid("Fixture", ["a", "b"], {}, "final", 7, 5)
        rows = []
        for c in exp.conditions:
            for s in exp.seeds:
                for reverse in ((False, True) if c.balanced else (False,)):
                    value = (100 if c.agents == ("a",) else 200) if c.kind == "solo" else (140 if reverse else 160)
                    rows.append(dict(condition=c.name, seeds=asdict(s), reversed=reverse, return_=value + 1000 * s.environment))
        result = frequency_statistics(rows, exp, self.settings)
        self.assertEqual(result["family_size"], 12)
        for row in result["comparisons"]:
            expected = {"a": 50, "b": -50, "solo_mean_descriptive": 0}[row["baseline"]]
            self.assertEqual(row["mean_delta"], expected)
            self.assertEqual(row["family_ci_low"], expected)
            self.assertEqual(row["family_ci_high"], expected)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            frequency_statistics(rows[:-1], exp, self.settings)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            frequency_statistics(rows + rows[:1], exp, self.settings)

    def test_copy_controls_require_full_trajectory_agreement_not_just_returns(self) -> None:
        exp = make_grid("Fixture", ["a", "b"], {"a": "ac", "b": "bc"}, "pilot", 7, 2)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            hashes = {"a": "A", "ac": "A", "b": "B", "bc": "B"}
            environment = {"game": "Fixture"}
            env_hash = hashlib.sha256(json.dumps(environment, sort_keys=True).encode()).hexdigest()
            weights_hash = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
            sink = JsonlSink(root / "records.jsonl", metadata=dict(checkpoint_hashes=hashes,
                             environment_sha256=env_hash, checkpoint_set_sha256=weights_hash))
            try:
                EvaluationRunner(Game, {"a": Policy(1), "ac": Policy(1), "b": Policy(0), "bc": Policy(0)}, sink).run(exp)
            finally:
                sink.close()
            manifest = dict(status="complete", configuration=asdict(exp), configuration_sha256=exp.digest(),
                            records_sha256=file_hash(root / "records.jsonl"), checkpoint_hashes=hashes,
                            environment=environment, environment_sha256=env_hash, checkpoint_set_sha256=weights_hash)
            (root / "run.json").write_text(json.dumps(manifest))
            audited, rows = audit_run(root)
            self.assertEqual(audited["fullgame_audit"]["exact_copy_episodes"], 8)
            self.assertEqual(len(rows), 28)
            records = [json.loads(line) for line in (root / "records.jsonl").read_text().splitlines()]
            changed = next(r for r in records if r["type"] == "step" and r["condition"] == "copy-a-1")
            changed["observation_sha256"] = "incorrect"
            (root / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
            manifest["records_sha256"] = file_hash(root / "records.jsonl")
            (root / "run.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "Copy switching"):
                audit_run(root)

    def test_matching_requires_complete_interval_inside_prospective_margin(self) -> None:
        source = make_grid("Fixture", ["a", "b"], {}, "final", 50, 10)
        exp = Experiment("Fixture", "calibration", source.seeds, (Condition("a", "solo", ("a",)), Condition("b", "solo", ("b",))))
        rule = dict(agents=["a", "b"], margin=17.5, configuration_sha256=exp.digest(),
                    bootstrap_seed=2026, bootstrap_repetitions=200, alpha=0.05)
        rows = [dict(type="episode", phase="full", condition=a, controllers=[a], schedule_kind="solo",
                     split="calibration", config_sha256=exp.digest(), epsilon=exp.epsilon, game=exp.game,
                     environment_sha256="env", checkpoint_hashes={"a": "A", "b": "B"},
                     seeds=asdict(s), return_=1000 * s.environment + (5 if a == "a" else 0))
                for s in exp.seeds for a in ("a", "b")]
        result = score_matching(rows, exp, rule, {"a": "A", "b": "B"})
        self.assertTrue(result["equivalence_established"])
        self.assertEqual((result["ci_low"], result["ci_high"]), (5, 5))
        noisy = copy.deepcopy(rows)
        for index, row in enumerate(noisy):
            if row["controllers"] == ["a"]:
                row["return_"] += 100 if index % 4 else -100
        self.assertFalse(score_matching(noisy, exp, rule, {"a": "A", "b": "B"})["equivalence_established"])
        for bad in (rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                score_matching(bad, exp, rule, {"a": "A", "b": "B"})
        with self.assertRaises(ValueError):
            score_matching(rows, exp, rule, {"a": "replaced", "b": "B"})

    def test_fullgame_freeze_requires_pilot_disjoint_seeds_and_honest_matching(self) -> None:
        exp = make_grid("Fixture", ["a", "b"], {}, "final", 50, 3)
        checkpoints = {a: Checkpoint(a, "Fixture", n, "unused", a, "fixture") for n, a in enumerate(("a", "b"))}
        validation = dict(passed=True, uninterrupted_reference=True, snapshot_restore_method=RESTORE_METHOD,
                          dependencies={"compatible": True}, environment=dict(game="Fixture", max_frames=108000),
                          checkpoint_hashes={"a": "a", "b": "b"}, validated_epsilons=[.001])
        plan = dict(scope="full-game-switching", selection=dict(selected_agents=["a", "b"],
                    calibration_environment_seeds=[1], score_matching_asserted=False),
                    experiment_sha256=[exp.digest()], game="Fixture", pilot_audit=dict(passed=True, exact_copy_episodes=8),
                    pilot_environment_seeds=[7, 8], frequency_analysis=self.settings,
                    practical_loss=None, target_ci_half_width=None, runtime_budget_seconds=100, storage_budget_bytes=100000,
                    branch_randomness="restore-common-starting-rng", interval_scope="pointwise-descriptive")
        validate_plan(plan, exp, checkpoints, validation)
        for mutation in (dict(pilot_audit=dict(passed=False, exact_copy_episodes=8)),
                         dict(pilot_environment_seeds=[50]),
                         dict(score_matching_report=dict(equivalence_established=False))):
            with self.assertRaises(ValueError):
                validate_plan(dict(plan, **mutation), exp, checkpoints, validation)

    def test_matching_to_frozen_paired_analysis_through_public_commands(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            aliases = {"ac": "a", "bc": "b"}
            hashes = {"a": "A", "ac": "A", "b": "B", "bc": "B"}
            checkpoint_file = root / "checkpoints.json"
            checkpoint_file.write_text(json.dumps(dict(checkpoints=[dict(identity=a, training_seed=n,
                game="Fixture", path="unused", sha256=hashes[a], source="fixture") for n, a in enumerate(("a", "b"))],
                identical_policy_aliases=aliases)))
            environment = dict(game="Fixture", max_frames=108000)
            dependencies = dict(compatible=True, installed={"test": "1"}, python="fixture")
            validation = dict(passed=True, uninterrupted_reference=True, snapshot_restore_method=RESTORE_METHOD,
                environment=environment, dependencies=dependencies, checkpoint_hashes=hashes,
                validated_epsilons=[.001], upstream_source_hashes={"original": "fixture"})
            validation_file = root / "validation.json"
            validation_file.write_text(json.dumps(validation))

            def saved_run(exp, target, config_file, plan_file=None):
                target.mkdir()
                config_file.write_text(json.dumps(asdict(exp)))
                used = {a: hashes[a] for c in exp.conditions for a in c.agents}
                metadata = dict(checkpoint_hashes=used,
                    checkpoint_set_sha256=hashlib.sha256(json.dumps(used, sort_keys=True).encode()).hexdigest(),
                    environment_sha256=hashlib.sha256(json.dumps(environment, sort_keys=True).encode()).hexdigest())
                sink = JsonlSink(target / "records.jsonl", metadata=metadata)
                try:
                    EvaluationRunner(Game, {a: Policy(1) for a in hashes}, sink).run(exp)
                finally:
                    sink.close()
                manifest = dict(metadata, status="complete", configuration=asdict(exp), configuration_sha256=exp.digest(),
                    checkpoint_manifest_sha256=file_hash(checkpoint_file), environment=environment, dependencies=dependencies,
                    upstream_source_hashes=validation["upstream_source_hashes"], snapshot_restore_method=RESTORE_METHOD,
                    records_sha256=file_hash(target / "records.jsonl"))
                if plan_file:
                    manifest.update(plan=json.loads(plan_file.read_text()), study_plan_sha256=file_hash(plan_file))
                (target / "run.json").write_text(json.dumps(manifest))

            seeds = make_grid("Fixture", ["a", "b"], {}, "final", 7, 3).seeds
            cal = Experiment("Fixture", "calibration", seeds, (Condition("a", "solo", ("a",)), Condition("b", "solo", ("b",))))
            cal_file = root / "cal.json"
            saved_run(cal, root / "cal", cal_file)
            rule_file = root / "rule.json"
            rule_file.write_text(json.dumps(dict(agents=["a", "b"], margin=17.5, configuration_sha256=cal.digest(),
                checkpoint_manifest_sha256=file_hash(checkpoint_file), validation_sha256=file_hash(validation_file),
                bootstrap_seed=2026, bootstrap_repetitions=200, alpha=.05)))
            selection_file = root / "matching.json"
            main(["match-scores", "--run", str(root / "cal"), "--config", str(cal_file),
                  "--rule", str(rule_file), "--manifest", str(checkpoint_file), "--validation", str(validation_file),
                  "--output", str(selection_file)])
            self.assertTrue(json.loads(selection_file.read_text())["equivalence_established"])
            final = Experiment("Fixture", "final", make_grid("Fixture", ["a", "b"], {}, "final", 20, 3).seeds,
                tuple(Condition(a + b, "paired", (a, b)) for a, b in (("a", "b"), ("b", "a"), ("a", "ac"), ("b", "bc"))), tau=3, horizon=4)
            config_file = root / "final.json"
            config_file.write_text(json.dumps(asdict(final)))
            settings_file = root / "paired-settings.json"
            settings_file.write_text(json.dumps(dict(comparison_family=[["a", "b"], ["b", "a"]], family_size=2,
                source_attempts_per_direction=3, self_control_attempts_per_agent=3, tau=3, horizon=4, epsilon=.001,
                bootstrap_seed=2026, bootstrap_repetitions=200, pointwise_alpha=.05, familywise_alpha=.05)))
            plan_file = root / "plan.json"
            main(["freeze", "--manifest", str(checkpoint_file), "--selection", str(selection_file),
                  "--validation", str(validation_file), "--configs", str(config_file),
                  "--analysis-settings", str(settings_file), "--practical-loss", "1", "--target-ci", "1",
                  "--max-seconds", "100", "--max-bytes", "1000000", "--output", str(plan_file)])
            saved_run(final, root / "final", config_file, plan_file)
            main(["analyze-matched", "--run", str(root / "final"), "--config", str(config_file),
                  "--plan", str(plan_file), "--manifest", str(checkpoint_file), "--validation", str(validation_file),
                  "--output", str(root / "analysis")])
            result = json.loads((root / "analysis" / "directional-report.json").read_text())
            self.assertEqual(result["controls"]["eligible"], 6)
            self.assertTrue(all(row["mean_delta"] == 0 for row in result["directions"]))
            from switching.directional import reproduce_summary
            self.assertEqual(reproduce_summary(root / "analysis")["directions"], result["directions"])


if __name__ == "__main__":
    unittest.main()
