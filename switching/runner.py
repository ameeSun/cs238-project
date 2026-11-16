"""One shared-environment runner for solo, switching, and paired evaluation."""

import hashlib
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol

from .config import Condition, Experiment
from .schedules import Schedule
from .snapshots import Environment, Snapshot, seed_external


class Policy(Protocol):
    def act(self, observation: Any, epsilon: float) -> int: ...
    def greedy(self, observation: Any) -> int: ...


class Sink(Protocol):
    def emit(self, record: Dict[str, Any]) -> None: ...


class JsonlSink:
    def __init__(self, path: Path, max_bytes: Optional[int] = None,
                 metadata: Optional[Dict[str, Any]] = None) -> None:
        self.file = path.open("x")
        self.max_bytes = max_bytes
        self.metadata = metadata or {}

    def emit(self, record: Dict[str, Any]) -> None:
        line = json.dumps(dict(self.metadata, **record), sort_keys=True, allow_nan=False) + "\n"
        if self.max_bytes is not None and self.file.tell() + len(line.encode()) > self.max_bytes:
            raise RuntimeError("Run storage budget exceeded; outputs are incomplete")
        self.file.write(line)
        if record["type"] in {"episode", "paired", "eligibility"}:
            self.file.flush()

    def close(self) -> None:
        self.file.close()


class RecordingSink:
    def __init__(self, downstream: Sink) -> None:
        self.records: List[Dict[str, Any]] = []
        self.downstream = downstream

    def emit(self, record: Dict[str, Any]) -> None:
        self.records.append(record)
        self.downstream.emit(record)


def observation_hash(observation: Any) -> str:
    if hasattr(observation, "detach"):
        data = observation.detach().cpu().numpy().tobytes()
    elif hasattr(observation, "tobytes"):
        data = observation.tobytes()
    else:
        data = json.dumps(observation, sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()


class EvaluationRunner:
    """Calls are single-threaded because upstream action selection uses global RNGs."""

    def __init__(self, environment_factory: Callable[[int], Environment],
                 policies: Mapping[str, Policy], sink: Sink,
                 representation: Optional[Callable[[Any], List[float]]] = None,
                 deadline: Optional[float] = None) -> None:
        self.environment_factory = environment_factory
        self.policies = policies
        self.sink = sink
        self.representation = representation
        self.deadline = deadline

    def _check_deadline(self) -> None:
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise RuntimeError("Run elapsed-runtime budget exceeded; outputs are incomplete")

    def verify_replay(self, environment_seed: int, exploration_seed: int,
                      prefix_actions: List[int], replay_actions: List[int]) -> Dict[str, Any]:
        if not replay_actions:
            raise ValueError("Replay validation requires at least one action")
        env = self.environment_factory(environment_seed)
        try:
            observation = env.reset()
            seed_external(exploration_seed)
            for action in prefix_actions:
                observation, _, done, _ = env.step(action)
                if done:
                    raise ValueError("Validation prefix ended the episode")
            saved = Snapshot.capture(env, observation, len(prefix_actions))
            branches = []
            for branch in range(2):
                # The reference runs on the untouched emulator after capture. Restoring
                # both sides would let a repeatably incorrect restoration pass.
                if branch:
                    observation = saved.restore(env)
                trace = [{"observation": observation_hash(observation), **env.status()}]
                for action in replay_actions:
                    observation, reward, done, info = env.step(action)
                    if "true_reward" in info and reward != info["true_reward"]:
                        raise ValueError("Evaluation rewards were clipped")
                    trace.append({"observation": observation_hash(observation), "reward": reward,
                                  "done": done, **env.status()})
                    if done:
                        break
                branches.append(trace)
            if branches[0] != branches[1]:
                raise RuntimeError("Snapshot replay diverged in observations, rewards, or counters")
            return {"passed": True, "compared_decisions": len(branches[0]) - 1,
                    "environment_seed": environment_seed, "exploration_seed": exploration_seed}
        finally:
            env.close()

    def verify_self_switch(self, experiment: Experiment, source: str, identical: str,
                           interval: int, horizon: int) -> Dict[str, Any]:
        exp = replace(experiment, trace=True)
        seed = exp.seeds[0]
        recording = RecordingSink(self.sink)
        checker = EvaluationRunner(self.environment_factory, self.policies, recording)
        traces = []
        for kind, agents in (("solo", (source,)), ("single", (source, identical))):
            condition = Condition("validation-" + source + "-" + kind, kind, agents, interval)
            env = self.environment_factory(seed.environment)
            start = len(recording.records)
            try:
                observation = env.reset()
                seed_external(seed.exploration)
                context = {"game": exp.game, "split": "pilot", "epsilon": exp.epsilon,
                           "config_sha256": exp.digest(), "condition": condition.name,
                           "schedule_kind": kind, "interval": interval, "controllers": list(agents),
                           "seeds": asdict(seed), "episode_id": condition.name}
                checker._rollout(env, observation, exp, context,
                                 schedule=Schedule(condition, seed.schedule),
                                 horizon=interval + horizon, phase="validation")
            finally:
                env.close()
            traces.append([(r["action"], r["reward"], r["observation_sha256"], r["frames"], r["lives"], r["done"])
                           for r in recording.records[start:] if r["type"] == "step"])
        if len(traces[0]) <= interval:
            raise RuntimeError("Uninterrupted control ended before the validation handoff")
        if traces[0] != traces[1]:
            raise RuntimeError("Uninterrupted control and identical-copy handoff diverged")
        return {"passed": True, "compared_decisions": len(traces[0]), "interval": interval}

    def run(self, experiment: Experiment) -> List[Dict[str, Any]]:
        required = {a for c in experiment.conditions for a in c.agents}
        if not required.issubset(self.policies):
            raise ValueError(f"Unknown policies: {required.difference(self.policies)}")
        summaries = []
        for condition in experiment.conditions:
            for seed in experiment.seeds:
                orientations = (False, True) if condition.balanced else (False,)
                for reverse in orientations:
                    env = self.environment_factory(seed.environment)
                    try:
                        observation = env.reset()
                        # Construction and reset cannot consume exploration randomness.
                        seed_external(seed.exploration)
                        context = {
                            "game": experiment.game, "split": experiment.split,
                            "config_sha256": experiment.digest(), "condition": condition.name,
                            "schedule_kind": condition.kind, "interval": condition.interval,
                            "episode_id": f"{condition.name}:{seed.environment}:{int(reverse)}",
                            "seeds": asdict(seed), "reversed": reverse,
                            "epsilon": experiment.epsilon,
                            "controllers": list(reversed(condition.agents)) if reverse else list(condition.agents),
                        }
                        if condition.kind == "solo":
                            context["controller"] = condition.agents[0]
                        if condition.kind == "paired":
                            summaries.append(self._paired(env, observation, experiment, condition, context))
                        else:
                            schedule = Schedule(condition, seed.schedule, reverse)
                            summaries.append(self._rollout(env, observation, experiment, context,
                                                           schedule=schedule))
                    finally:
                        env.close()
        return summaries

    def _rollout(self, env: Environment, observation: Any, exp: Experiment,
                 context: Dict[str, Any], schedule: Optional[Schedule] = None,
                 controller: Optional[str] = None, start: int = 0,
                 horizon: Optional[int] = None, phase: str = "full",
                 previous_controller: Optional[str] = None) -> Dict[str, Any]:
        total, decisions = 0.0, 0
        done = False
        previous = previous_controller
        pending: List[Dict[str, Any]] = []
        handoffs, loss_windows, terminal_windows = 0, 0, 0
        started = time.perf_counter()
        while not done and (horizon is None or decisions < horizon):
            self._check_deadline()
            decision = start + decisions
            active = schedule.controller(decision) if schedule else controller
            if active is None:
                raise ValueError("A schedule or controller is required")
            before = env.status()
            if previous is not None and previous != active:
                handoffs += 1
                pending.append({"decision": decision, "source": previous, "target": active,
                                "remaining": exp.event_window, "life_loss": False,
                                "terminated": False, "return": 0.0})
            previous = active
            if exp.observation_stride and decision % exp.observation_stride == 0:
                sample: Dict[str, Any] = dict(context, type="observation", phase=phase,
                                              controller=active, decision=decision,
                                              observation_sha256=observation_hash(observation),
                                              greedy_actions={k: p.greedy(observation)
                                                              for k, p in self.policies.items()})
                if self.representation:
                    sample["features"] = self.representation(observation)
                self.sink.emit(sample)
            action = self.policies[active].act(observation, exp.epsilon)
            observation, reward, done, info = env.step(action)
            # Fail loudly if a wrapper has started clipping evaluation rewards.
            if "true_reward" in info and reward != info["true_reward"]:
                raise ValueError("Evaluation rewards were clipped")
            after = env.status()
            total += float(reward)
            decisions += 1
            if exp.trace:
                self.sink.emit(dict(context, type="step", phase=phase, controller=active,
                                    decision=decision, action=int(action), reward=float(reward),
                                    lives=after["lives"], frames=after["frames"], done=bool(done),
                                    termination_reason=after.get("termination_reason"),
                                    observation_sha256=observation_hash(observation)))
            completed = []
            for event in pending:
                event["remaining"] -= 1
                event["return"] += float(reward)
                event["life_loss"] |= after["lives"] < before["lives"]
                event["terminated"] |= bool(done)
                if not event["remaining"] or done:
                    loss_windows += int(event["life_loss"])
                    terminal_windows += int(event["terminated"])
                    self.sink.emit(dict(context, type="handoff", phase=phase, **event))
                    completed.append(event)
            pending = [event for event in pending if event not in completed]
        for event in pending:
            # A finite continuation may end before a full event window is observed.
            self.sink.emit(dict(context, type="handoff", phase=phase, censored=True, **event))
        result = dict(context, type="episode", phase=phase, return_=total,
                      decisions=decisions, start_decision=start, done=bool(done),
                      handoffs=handoffs, life_loss_windows=loss_windows,
                      termination_windows=terminal_windows, **env.status(),
                      elapsed_seconds=time.perf_counter() - started)
        self.sink.emit(result)
        return result

    def _paired(self, env: Environment, observation: Any, exp: Experiment,
                condition: Condition, context: Dict[str, Any]) -> Dict[str, Any]:
        source, target = condition.agents
        source_episode = f"{exp.game}:{exp.split}:{source}:{context['seeds']['environment']}:{context['seeds']['exploration']}"
        context = dict(context, source=source, target=target, source_episode=source_episode,
                       tau=exp.tau, horizon=exp.horizon)
        # Roll out the source prefix while retaining its final observation through the env snapshot.
        done = False
        for decision in range(exp.tau):
            self._check_deadline()
            action = self.policies[source].act(observation, exp.epsilon)
            observation, reward, done, info = env.step(action)
            if "true_reward" in info and reward != info["true_reward"]:
                raise ValueError("Evaluation rewards were clipped")
            if exp.trace:
                self.sink.emit(dict(context, type="step", phase="prefix", controller=source,
                                    decision=decision, action=int(action), reward=float(reward),
                                    done=bool(done), observation_sha256=observation_hash(observation),
                                    **env.status()))
            if done:
                result = dict(context, type="eligibility", eligible=False,
                              source_decisions=decision + 1, **env.status())
                self.sink.emit(result)
                return result
        self.sink.emit(dict(context, type="eligibility", eligible=True, source_decisions=exp.tau))
        snapshot = Snapshot.capture(env, observation, exp.tau)
        if exp.observation_stride:
            sample = dict(context, type="observation", phase="handoff", controller=source,
                          decision=exp.tau, handoff_observation=True,
                          observation_sha256=observation_hash(observation),
                          greedy_actions={key: policy.greedy(observation)
                                          for key, policy in self.policies.items()})
            if self.representation:
                sample["features"] = self.representation(observation)
            self.sink.emit(sample)
        branches = {}
        for branch, identity in (("continue", source), ("handoff", target)):
            restored = snapshot.restore(env)
            branch_context = dict(context, branch=branch,
                                  handoff_observation_sha256=observation_hash(restored))
            branches[branch] = self._rollout(env, restored, exp, branch_context,
                                             controller=identity, start=exp.tau,
                                             horizon=exp.horizon, phase="continuation",
                                             previous_controller=source if branch == "handoff" else None)
        result = dict(context, type="paired", eligible=True,
                      continue_return=branches["continue"]["return_"],
                      handoff_return=branches["handoff"]["return_"],
                      delta=branches["handoff"]["return_"] - branches["continue"]["return_"],
                      continue_decisions=branches["continue"]["decisions"],
                      handoff_decisions=branches["handoff"]["decisions"])
        self.sink.emit(result)
        return result
