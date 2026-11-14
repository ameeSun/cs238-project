"""Real-environment checks exercised through the same public evaluation runner."""

import copy
from typing import Any, Callable, Dict, List, Mapping

from .config import Condition, EpisodeSeed, Experiment
from .runner import EvaluationRunner, Policy, Sink
from .snapshots import Environment


class Collector:
    def __init__(self, downstream: Sink) -> None:
        self.records: List[Dict[str, Any]] = []
        self.downstream = downstream

    def emit(self, record: Dict[str, Any]) -> None:
        self.records.append(record)
        self.downstream.emit(record)


def verify(factory: Callable[[int], Environment], policies: Mapping[str, Policy],
           sink: Sink, game: str, seed: EpisodeSeed, max_frames: int = 108000,
           tau: int = 32, horizon: int = 64) -> Dict[str, Any]:
    checks = []
    for identity, policy in policies.items():
        alias = identity + "__identical_control"
        identical = policy.identical_copy() if hasattr(policy, "identical_copy") else copy.deepcopy(policy)
        selected = {identity: policy, alias: identical}
        collected = Collector(sink)
        runner = EvaluationRunner(factory, selected, collected)
        replay = runner.verify_replay(seed.environment, seed.exploration,
                                      prefix_actions=[0] * tau, replay_actions=[0, 1] * (horizon // 2))
        if replay["compared_decisions"] < 2:
            raise RuntimeError("Replay ended too early to validate")
        for epsilon in (0.001, 0.0, 1.0):
            exp = Experiment(game, "pilot", (seed,), (
                Condition("continue", "paired", (identity, alias)),),
                epsilon=epsilon, tau=tau, horizon=horizon, max_frames=max_frames)
            start = len(collected.records)
            result = runner.run(exp)[0]
            if not result.get("eligible") or result.get("delta") != 0:
                raise RuntimeError("Identical-policy paired continuation failed")
            steps = [row for row in collected.records[start:] if row["type"] == "step"
                     and row["phase"] == "continuation"]
            traces = {}
            for branch in ("continue", "handoff"):
                traces[branch] = [(r["observation_sha256"], r["reward"], r["action"], r["frames"], r["lives"])
                                  for r in steps if r["branch"] == branch]
            if traces["continue"] != traces["handoff"]:
                raise RuntimeError("Identical-policy continuation trajectories diverged")
            checks.append({"checkpoint": identity, "epsilon": epsilon, "paired": True,
                           "replay": replay, "continuation_decisions": len(traces["continue"])})
    return {"passed": True, "checks": checks, "validated_epsilons": [0.001, 0.0, 1.0],
            "clone_api": "cloneSystemState/restoreSystemState", "tau": tau, "horizon": horizon}
