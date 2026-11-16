import itertools
import hashlib
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from switching.config import Condition, EpisodeSeed, Experiment
from switching.directional import analyze_files, directional_statistics, reproduce_summary
from switching.runner import EvaluationRunner, JsonlSink
from switching.snapshots import RESTORE_METHOD
from switching.study import file_hash
from tests.fixtures import Game, MemorySink, Policy


class DirectionalTests(unittest.TestCase):
    def test_file_workflow_checks_exact_copy_trajectories_even_when_rewards_match(self) -> None:
        names = ["a", "b", "c"]
        family = list(itertools.permutations(names, 2))
        seeds = tuple(EpisodeSeed(n, n + 100, n + 200) for n in range(7, 10))
        policies = {"a": Policy(1), "b": Policy(0), "c": Policy(1)}
        hashes = {name: name for name in names}
        for name in names:
            policies[name + "-copy"] = Policy(policies[name].action)
            hashes[name + "-copy"] = name
        settings = {"comparison_family": family, "family_size": 6, "source_attempts_per_direction": 3,
                    "self_control_attempts_per_agent": 3, "tau": 3, "horizon": 4, "epsilon": 0,
                    "bootstrap_seed": 2026, "bootstrap_repetitions": 200,
                    "pointwise_alpha": 0.05, "familywise_alpha": 0.05}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoints = root / "checkpoints.json"
            checkpoints.write_text(json.dumps({"checkpoints": [dict(identity=name, game="Breakout",
                training_seed=index, path="unused", sha256=name, source="fixture")
                for index, name in enumerate(names)],
                "identical_policy_aliases": {name + "-copy": name for name in names}}))
            environment = {"game": "Breakout", "rom_sha256": "fixture"}
            dependencies = {"compatible": True, "installed": {"test": "1"}, "python": "fixture"}
            validation = root / "breakout-validation-replay.json"
            validation.write_text(json.dumps({"passed": True, "snapshot_restore_method": RESTORE_METHOD,
                "checkpoint_hashes": hashes, "environment": environment, "dependencies": dependencies,
                "upstream_source_hashes": {"fixture": "original"}}))
            frozen_files = [checkpoints, validation]
            for control in (False, True):
                stem = "breakout-directional-controls" if control else "breakout-directional"
                conditions = (tuple(Condition(name, "paired", (name, name + "-copy")) for name in names)
                              if control else tuple(Condition(a + b, "paired", (a, b)) for a, b in family))
                exp = Experiment("Breakout", "final", seeds, conditions, epsilon=0, tau=3, horizon=4)
                config = root / (stem + "-v2.json")
                config.write_text(json.dumps(asdict(exp)))
                plan = root / (stem + "-plan-v2.json")
                plan_data = {"scope": "directional-handoff", "experiment_sha256": [exp.digest()],
                    "checkpoint_manifest_sha256": file_hash(checkpoints), "validation_sha256": file_hash(validation)}
                plan.write_text(json.dumps(plan_data))
                frozen_files.extend([config, plan])
                run = root / ("controls" if control else "main")
                run.mkdir()
                used_hashes = {key: value for key, value in hashes.items() if control or key in names}
                checkpoint_set = hashlib.sha256(json.dumps(used_hashes, sort_keys=True).encode()).hexdigest()
                environment_hash = hashlib.sha256(json.dumps(environment, sort_keys=True).encode()).hexdigest()
                sink = JsonlSink(run / "records.jsonl", metadata={"checkpoint_hashes": used_hashes,
                    "checkpoint_set_sha256": checkpoint_set, "environment_sha256": environment_hash})
                try:
                    EvaluationRunner(Game, policies, sink).run(exp)
                finally:
                    sink.close()
                (run / "run.json").write_text(json.dumps({"status": "complete",
                    "configuration": asdict(exp), "configuration_sha256": exp.digest(),
                    "snapshot_restore_method": RESTORE_METHOD, "checkpoint_hashes": used_hashes,
                    "checkpoint_manifest_sha256": file_hash(checkpoints), "plan": plan_data,
                    "environment": environment, "dependencies": dependencies,
                    "upstream_source_hashes": {"fixture": "original"},
                    "checkpoint_set_sha256": checkpoint_set, "environment_sha256": environment_hash,
                    "study_plan_sha256": file_hash(plan), "records_sha256": file_hash(run / "records.jsonl")}))
            analysis = root / "breakout-directional-analysis.json"
            analysis.write_text(json.dumps(settings))
            frozen_files.append(analysis)
            preregistration = root / "preregistration.json"
            preregistration.write_text(json.dumps({"files_sha256": {str(p): file_hash(p) for p in frozen_files}}))
            result = analyze_files(preregistration, root / "main", root / "controls", root / "analysis")
            self.assertTrue(result["controls"]["all_deltas_zero"])
            self.assertEqual(len(result["directions"]), 6)
            reproduced = reproduce_summary(root / "analysis")
            self.assertEqual(reproduced["directions"], result["directions"])
            # Matching internal checksums alone cannot authorize changed provenance.
            manifest_path = root / "main" / "run.json"
            original_manifest = manifest_path.read_text()
            for field, value in (("checkpoint_hashes", {name: "replaced" for name in names}),
                                 ("environment", {"game": "Breakout", "rom_sha256": "other"})):
                manifest = json.loads(original_manifest)
                manifest[field] = value
                manifest_path.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "identities or environment"):
                    analyze_files(preregistration, root / "main", root / "controls", root / "bad-identity")
            manifest_path.write_text(original_manifest)
            main_path = root / "main" / "records.jsonl"
            original_rows = main_path.read_text()
            rows = [json.loads(line) for line in original_rows.splitlines()]
            rows[0]["seeds"]["exploration"] += 1
            main_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            manifest = json.loads(original_manifest)
            manifest["records_sha256"] = file_hash(main_path)
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "seed tuple"):
                analyze_files(preregistration, root / "main", root / "controls", root / "bad-seeds")
            main_path.write_text(original_rows)
            manifest_path.write_text(original_manifest)
            # Simulate the observed native-clone bug while preserving every reward.
            path = root / "controls" / "records.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            changed = next(row for row in rows if row["type"] == "step" and row.get("branch") == "handoff")
            changed["observation_sha256"] = "incorrect restored observation"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            manifest = json.loads((root / "controls" / "run.json").read_text())
            manifest["records_sha256"] = file_hash(path)
            (root / "controls" / "run.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "control trajectories differ"):
                analyze_files(preregistration, root / "main", root / "controls", root / "bad-analysis")

    def test_opposite_effects_cancel_under_shared_seed_block_bootstrap(self) -> None:
        names = ["a", "b", "c"]
        family = list(itertools.permutations(names, 2))
        seeds = tuple(EpisodeSeed(n, n + 100, n + 200) for n in range(7, 12))
        policies = {"a": Policy(1), "b": Policy(0), "c": Policy(1)}
        hashes = {name: name for name in names}
        for name in names:
            policies[name + "-copy"] = Policy(policies[name].action)
            hashes[name + "-copy"] = name
        factory = lambda seed: Game(seed, 3 if seed == 7 else 12)
        main, controls = MemorySink({"checkpoint_hashes": hashes}), MemorySink({"checkpoint_hashes": hashes})
        for sink, conditions in ((main, tuple(Condition(a + b, "paired", (a, b)) for a, b in family)),
                                 (controls, tuple(Condition(a, "paired", (a, a + "-copy")) for a in names))):
            EvaluationRunner(factory, policies, sink).run(Experiment("Breakout", "final", seeds,
                conditions, epsilon=0, tau=3, horizon=4))
        settings = {"comparison_family": family, "family_size": 6, "source_attempts_per_direction": 5,
                    "self_control_attempts_per_agent": 5, "tau": 3, "horizon": 4, "epsilon": 0,
                    "bootstrap_seed": 2026, "bootstrap_repetitions": 1000,
                    "pointwise_alpha": 0.05, "familywise_alpha": 0.05}
        result = directional_statistics(main.records, controls.records, settings)
        effects = {(row["source"], row["target"]): row for row in result["directions"]}
        self.assertLess(effects[("a", "b")]["family_ci_high"], 0)
        self.assertGreater(effects[("b", "a")]["family_ci_low"], 0)
        self.assertEqual(effects[("a", "b")]["attempted"], 5)
        self.assertEqual(effects[("a", "b")]["eligible"], 4)
        self.assertEqual(result["controls"]["eligible"], 12)
        self.assertEqual(result["aggregate"]["environment_seed_blocks"], 5)
        # Each seed's positive and negative effects cancel analytically. Independent
        # resampling of directions would invent aggregate uncertainty here.
        self.assertAlmostEqual(result["aggregate"]["mean_delta"], 0)
        self.assertAlmostEqual(result["aggregate"]["ci_low"], 0)
        self.assertAlmostEqual(result["aggregate"]["ci_high"], 0)
        sparse_main, sparse_controls = MemorySink({"checkpoint_hashes": hashes}), MemorySink({"checkpoint_hashes": hashes})
        sparse_factory = lambda seed: Game(seed, 12 if seed == 11 else 3)
        for sink, conditions in ((sparse_main, tuple(Condition(a + b, "paired", (a, b)) for a, b in family)),
                                 (sparse_controls, tuple(Condition(a, "paired", (a, a + "-copy")) for a in names))):
            EvaluationRunner(sparse_factory, policies, sink).run(Experiment("Breakout", "final", seeds,
                conditions, epsilon=0, tau=3, horizon=4))
        sparse = directional_statistics(sparse_main.records, sparse_controls.records, settings)
        self.assertIsNone(sparse["aggregate"]["ci_low"])
        self.assertTrue(all(row["family_adjusted_evidence"] == "unavailable" for row in sparse["directions"]))


if __name__ == "__main__":
    unittest.main()
