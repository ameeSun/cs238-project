import hashlib
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from switching.equivalence_study import audit, rollout
from switching.runner import JsonlSink, observation_hash
from switching.study import file_hash


class EquivalenceAuditTests(unittest.TestCase):
    def build(self, root):
        import torch
        config = dict(source_seed_bases={"seed0": 59000, "seed2": 59100}, attempts_per_source=2,
            copies_per_source=1, horizon=3, epsilon=.001, warmup_min=250, warmup_max=500)
        (root / "bank").mkdir()
        (root / "evaluation").mkdir()
        class Env:
            def __init__(self):
                self.t = 0
                self.decisions = 250
                self.wrapped = type("Wrapped", (), {"ale": self})()
            def getRAM(self):
                ram = [0] * 128
                ram[101] = 0 if self.t == 1 else 100
                return ram
            def status(self):
                return dict(frames=1000+4*self.t, lives=5, termination_reason=None)
            def step(self, action):
                self.t += 1
                self.decisions += 1
                return [self.t], 2, False, {}
        class Policy:
            def act(self, obs, epsilon):
                return 2
        bank, pairs = [], []
        sink = JsonlSink(root / "evaluation/records.jsonl")
        for source, base in config["source_seed_bases"].items():
            for index in range(2):
                seed = base + index
                identity = f"{source}-{seed}"
                state = dict(case_id=identity, source=source, environment_seed=seed, exploration_seed=seed+1000000,
                    source_episode=f"Breakout:equivalence:{identity}", eligible=True, context="active_no_recent_reward",
                    decisions=250, status=Env().status(), observation_sha256=observation_hash([0]),
                    native_sha256=hashlib.sha256(b"native").hexdigest(), snapshot_sha256="snapshot",
                    rng_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                    recent_history=[dict(ball=dict(absent=False,present=True,ram_x=i,ram_y=100),reward=0,lives=5) for i in range(30)])
                bank.append(state)
                outcomes = {}
                for branch in (["seed0", "seed2", "seed0-copy"] if index == 0 else ["seed0", "seed2"]):
                    with patch("switching.equivalence_study.native_bytes", return_value=b"native"):
                        outcomes[branch] = rollout(Env(), [0], Policy(), config, sink, identity, branch, time.monotonic()+10)
                pairs.append(dict(case_id=identity, source=source, source_episode=state["source_episode"],
                    snapshot_sha256="snapshot", copy_control=index==0,
                    returns={b:r["return_"] for b,r in outcomes.items()},delta=0,
                    trace_sha256={b:r["trace_sha256"] for b,r in outcomes.items()}))
        sink.close()
        for path, rows in ((root / "bank/bank.jsonl", bank),(root / "evaluation/paired.jsonl", pairs)):
            path.write_text("".join(json.dumps(r)+"\n" for r in rows))
        meta = dict(status="complete", configuration=config, environment={}, plan_sha256="plan", started_utc="a",
                    completed_utc="b", bank_sha256=file_hash(root / "bank/bank.jsonl"))
        (root / "bank/run.json").write_text(json.dumps(meta))
        meta.update(started_utc="c", records_sha256=file_hash(root / "evaluation/records.jsonl"),
                    paired_sha256=file_hash(root / "evaluation/paired.jsonl"))
        (root / "evaluation/run.json").write_text(json.dumps(meta))
        return config

    def test_audit_checks_full_horizon_unclipped_rewards_and_common_starts(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch unavailable")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.build(root)
            pairs = audit(root, config)
            self.assertEqual(len(pairs),4)
            self.assertTrue(all(r["returns"]["seed0"]==6 for r in pairs))
            trace = root / "evaluation/records.jsonl"
            original = trace.read_text()
            for field, value in (("rng_sha256", "wrong"), ("decisions", 251)):
                rows = [json.loads(x) for x in original.splitlines()]
                rows[0][field] = value
                trace.write_text("".join(json.dumps(r)+"\n" for r in rows))
                meta = json.loads((root / "evaluation/run.json").read_text())
                meta["records_sha256"] = file_hash(trace)
                (root / "evaluation/run.json").write_text(json.dumps(meta))
                with self.assertRaises(ValueError):
                    audit(root, config)

    def test_inconsistent_ball_absence_and_serve_action_are_rejected(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch unavailable")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.build(root)
            trace = root / "evaluation/records.jsonl"
            rows = [json.loads(x) for x in trace.read_text().splitlines()]
            first_forced = next(r for r in rows if r["type"]=="step" and r["forced_serve"])
            first_forced["action"] = 2
            trace.write_text("".join(json.dumps(r)+"\n" for r in rows))
            meta = json.loads((root / "evaluation/run.json").read_text())
            meta["records_sha256"] = file_hash(trace)
            (root / "evaluation/run.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,"serve"):
                audit(root, config)
