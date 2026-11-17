"""Saved-trace audit regressions; fixture outcomes are not game results."""

import argparse
import hashlib
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from switching.config import Condition, EpisodeSeed, Experiment
from switching.launch_analysis import analyze_files, reproduce_bundle
from switching.study import file_hash


class LaunchWorkflowTests(unittest.TestCase):
    def test_audit_rejects_changed_rng_clock_or_launch_actions_despite_valid_checksums(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bank_dir, run_dir = root / "bank", root / "run"
            bank_dir.mkdir()
            run_dir.mkdir()
            exp = Experiment("Breakout", "pilot", (EpisodeSeed(10, 20, 30),),
                (Condition("source0", "paired", ("seed0", "seed2")), Condition("source2", "paired", ("seed2", "seed0"))), tau=3, horizon=4)
            settings = dict(alpha=.05, bootstrap_seed=2026, bootstrap_repetitions=200, minimum_category_episodes=10)
            config = dict(experiment=asdict(exp), analysis=settings, copy_controls_per_context=1, launch_max_decisions=8,
                          recent_window=1, waiting_window=2, motion_window=2)
            config_file, manifest_file, validation_file = root / "config.json", root / "checkpoints.json", root / "validation.json"
            config_file.write_text(json.dumps(config))
            checkpoint_hashes = {"seed0": "A", "seed0-copy": "A", "seed2": "B", "seed2-copy": "B"}
            manifest_file.write_text(json.dumps(dict(checkpoints=[dict(identity=name, game="Breakout", training_seed=i,
                path="unused", sha256=checkpoint_hashes[name], source="fixture") for i, name in enumerate(("seed0", "seed2"))],
                identical_policy_aliases={"seed0-copy": "seed0", "seed2-copy": "seed2"})))
            environment, dependencies = {"game": "Breakout"}, dict(compatible=True, installed={}, python="fixture")
            validation_file.write_text(json.dumps(dict(environment=environment, dependencies=dependencies)))
            plan_file = root / "plan.json"
            plan_file.write_text(json.dumps(dict(config_path=str(config_file), manifest_sha256=file_hash(manifest_file),
                validation_sha256=file_hash(validation_file), files_sha256={str(config_file): file_hash(config_file)})))
            plan_hash = file_hash(plan_file)
            bank = [dict(case_id=source + "-10", source=source, target=target, source_episode=f"Breakout:launch:{source}:10:20",
                         eligible=True, context=category, decisions=3, seeds=asdict(exp.seeds[0]),
                         native_state_sha256=source, observation_sha256=source,
                         recent_history=[dict(lives=5, reward=0, ball=dict(absent=source == "seed0", present=source == "seed2",
                                         ram_x=i, ram_y=0 if source == "seed0" else 100)) for i in range(3)])
                    for source, target, category in (("seed0", "seed2", "waiting_launch"), ("seed2", "seed0", "active_no_recent_reward"))]
            (bank_dir / "bank.jsonl").write_text("".join(json.dumps(r) + "\n" for r in bank))
            (bank_dir / "bank-run.json").write_text(json.dumps(dict(status="complete", configuration=config,
                environment=environment, dependencies=dependencies, plan_sha256=plan_hash,
                bank_sha256=file_hash(bank_dir / "bank.jsonl"), checkpoint_manifest_sha256=file_hash(manifest_file),
                completed_utc="2026-01-01T00:00:10Z")))
            records = []
            for state in bank:
                for stage in (("natural", "standardized_launch") if state["context"] == "waiting_launch" else ("natural",)):
                    actions = [] if stage == "natural" else [1, 1]
                    start = 3 + len(actions)
                    context = dict(case_id=state["case_id"], source=state["source"], target=state["target"],
                        source_episode=state["source_episode"], seeds=state["seeds"], category=state["context"],
                        stage=stage, launch_actions=actions, launch_plan_sha256=plan_hash, checkpoint_hashes=checkpoint_hashes)
                    totals, digests = {}, {}
                    for branch in ("continue", "handoff", "copy"):
                        native = state["source"] if stage == "natural" else "launched"
                        records.append(dict(context, type="branch_start", branch=branch, decision=start,
                            native_state_sha256=native, observation_sha256=native, exploration_rng_sha256="rng", ball={"present": True}))
                        reward = 1 if stage == "standardized_launch" or (state["source"] == "seed0" and branch == "handoff") else 0
                        digest = hashlib.sha256()
                        for i in range(4):
                            row = dict(context, type="step", branch=branch, decision=start + i, action=2,
                                reward=reward, lives=5, frames=4 * (start + i + 1), done=False,
                                observation_sha256=str(i), controller=state["source"] if branch == "continue"
                                else state["target"] if branch == "handoff" else state["source"] + "-copy")
                            records.append(row)
                            digest.update(json.dumps([row[k] for k in ("decision", "action", "reward", "lives", "frames", "done", "observation_sha256")]).encode())
                        totals[branch], digests[branch] = reward * 4, digest.hexdigest()
                    records.append(dict(context, type="paired", copy_control=True, trace_sha256=digests,
                        continue_return=totals["continue"], handoff_return=totals["handoff"],
                        delta=totals["handoff"] - totals["continue"], continue_decisions=4, handoff_decisions=4))
                    records.append(dict(context, type="handoff", branch="copy", target=state["source"] + "-copy"))
            path = run_dir / "records.jsonl"
            metadata = dict(status="complete", copy_controls_passed=True, copy_controls=3,
                plan_sha256=plan_hash, checkpoint_hashes=checkpoint_hashes, bank_path=str(bank_dir),
                configuration=config, environment=environment, dependencies=dependencies, started_utc="2026-01-01T00:00:11Z",
                bank_sha256=file_hash(bank_dir / "bank.jsonl"), bank_manifest_sha256=file_hash(bank_dir / "bank-run.json"))

            def save():
                path.write_text("".join(json.dumps(r) + "\n" for r in records))
                (run_dir / "run.json").write_text(json.dumps(dict(metadata, records_sha256=file_hash(path))))

            save()
            args = argparse.Namespace(plan=plan_file, run=run_dir, output=root / "analysis", manifest=manifest_file, validation=validation_file)
            # Rendering is independently exercised on real study data.
            from unittest.mock import patch
            with patch("switching.launch_analysis.plot_results"):
                analyze_files(args)
            self.assertEqual(reproduce_bundle(root / "analysis")["comparisons"], 10)
            target = next(r for r in records if r["type"] == "branch_start" and r["stage"] == "standardized_launch" and r["branch"] == "handoff")
            for field, value in (("exploration_rng_sha256", "wrong"), ("decision", 0), ("launch_actions", [0, 0])):
                original = target[field]
                target[field] = value
                save()
                with self.assertRaises(ValueError):
                    analyze_files(argparse.Namespace(**dict(vars(args), output=root / "invalid")))
                target[field] = original


if __name__ == "__main__":
    unittest.main()
