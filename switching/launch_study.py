"""Controlled, ROM-validated Breakout launch-context experiment."""

import hashlib
import json
import pickle
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import Experiment, load_checkpoints
from .policies import ALEEnvironment, TorchPolicy, dependency_report, load_upstream
from .runner import EvaluationRunner, JsonlSink, observation_hash
from .snapshots import Snapshot, restore_randomness, seed_external, RESTORE_METHOD
from .study import file_hash


def ball_state(env: Any, require_pixels: bool = False) -> Dict[str, Any]:
    """Read-only RAM detector, cross-validated against the installed ROM."""
    ram = env.wrapped.ale.getRAM()
    x, y = int(ram[99]), int(ram[101])
    ram_present = 0 < y <= 187
    visible = None
    if require_pixels and ram_present:
        screen = env.rgb()
        px, py = x - 49, y + 9
        roi = screen[max(0, py - 2):min(210, py + 6), max(0, px - 2):min(160, px + 4)]
        visible = bool(((roi == [200, 72, 72]).all(axis=-1)).any())
    return dict(ram_x=x, ram_y=y, present=ram_present and (bool(visible) if require_pixels else True),
                ram_present=ram_present, visible=visible, absent=y == 0,
                x=x - 49 if 0 < y <= 187 else None, y=y + 9 if 0 < y <= 187 else None)


def classify_context(history: Sequence[Dict[str, Any]], recent_window: int = 10,
                     waiting_window: int = 30, motion_window: int = 8) -> Optional[str]:
    if len(history) < waiting_window:
        return None
    waiting = history[-waiting_window:]
    if (all(r["ball"]["absent"] for r in waiting)
            and len({r["lives"] for r in waiting}) == 1 and all(r["reward"] == 0 for r in waiting)):
        return "waiting_launch"
    moving = history[-motion_window:]
    positions = {(r["ball"]["ram_x"], r["ball"]["ram_y"]) for r in moving if r["ball"]["present"]}
    if history[-1]["ball"]["present"] and len(positions) >= 2:
        return "active_recent_reward" if any(r["reward"] > 0 for r in history[-recent_window:]) else "active_no_recent_reward"
    return None


def native_bytes(env: Any) -> bytes:
    # ALE 0.7.4's serialize() decodes binary as UTF-8; its pickle binding
    # correctly exposes the binary system state, including emulator RNG.
    return pickle.dumps(env.wrapped.ale.cloneSystemState(), protocol=4)


def save_recipe(env: Any, snapshot: Snapshot, path: Path) -> Dict[str, Any]:
    """Trusted local state file; action replay restores omitted sticky history."""
    import torch
    payload = dict(seed=env.seed, actions=list(env.action_history), observation=snapshot.observation,
                   randomness=snapshot.randomness, decision=snapshot.decision, status=env.status(),
                   native=native_bytes(env), ram=env.wrapped.ale.getRAM().tolist())
    torch.save(payload, path)
    return payload


def restore_recipe(env: Any, payload: Dict[str, Any]) -> Any:
    import torch
    if env.seed != payload["seed"]:
        raise ValueError("Saved state belongs to a different environment seed")
    state = dict(ale=pickle.loads(payload["native"]), actions=tuple(payload["actions"]),
                 buffer=[frame.clone() for frame in payload["observation"][0]],
                 decisions=payload["decision"], status=payload["status"])
    # Recreate the seeded emulator through the validated adapter. reset_game()
    # alone does not rewind the emulator RNG or global frame clock.
    env.restore(state)
    observation = payload["observation"].clone()
    if (env.wrapped.ale.cloneSystemState() != pickle.loads(payload["native"])
            or native_bytes(env) != payload["native"] or not torch.equal(observation, payload["observation"])
            or env.status() != payload["status"] or env.wrapped.ale.getRAM().tolist() != payload["ram"]
            or env.decisions != payload["decision"]):
        raise ValueError("Durable state replay did not reproduce emulator, stack, RAM, and counters")
    restore_randomness(payload["randomness"])
    return observation


def normalize_launch(env: Any, observation: Any, maximum: int, require_pixels: bool = False) -> Tuple[Any, List[int], float]:
    """Serve with common requested FIREs until the ball is observed moving."""
    previous = ball_state(env, require_pixels)
    initial_lives = env.status()["lives"]
    actions, reward_sum = [], 0.0
    for _ in range(maximum):
        observation, reward, done, _ = env.step(1)
        actions.append(1)
        reward_sum += float(reward)
        current = ball_state(env, require_pixels)
        if done or env.status()["lives"] != initial_lives:
            raise RuntimeError("Common launch intervention terminated or lost a life")
        if previous["present"] and current["present"] and (previous["ram_x"], previous["ram_y"]) != (current["ram_x"], current["ram_y"]):
            return observation, actions, reward_sum
        previous = current
    raise RuntimeError("Waiting-state launch failed; do not silently discard this case")


def validate_detector(args: Any) -> None:
    from .cli import write_json
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    original = load_upstream(args.upstream)
    entries = load_checkpoints(args.manifest)
    args.output.mkdir(parents=True, exist_ok=False)
    validation = json.loads(args.validation.read_text())
    checks = []
    for seed in range(49005, 49010):
        env = ALEEnvironment(original, "Breakout", seed)
        try:
            if env.metadata() != validation["environment"]:
                raise ValueError("Detector validation uses a different ROM/environment")
            observation = env.reset()
            history = []
            for _ in range(30):
                observation, reward, done, _ = env.step(0)
                history.append(dict(ball=ball_state(env, True), reward=reward, lives=env.status()["lives"]))
                if done:
                    raise RuntimeError("NOOP validation unexpectedly terminated")
            if classify_context(history) != "waiting_launch":
                raise RuntimeError("Reset plus NOOP was not classified as awaiting launch")
            saved = Snapshot.capture(env, observation, env.decisions)
            recipe_path = args.output / f"development-{seed}.pt"
            recipe = save_recipe(env, saved, recipe_path)
            reference = []
            mixed_actions = [2, 3, 0, 2, 0] * 4
            for action in mixed_actions:
                observation, reward, done, _ = env.step(action)
                reference.append((observation_hash(observation), reward, done, ball_state(env)))
            if any(b[3]["present"] for b in reference):
                raise RuntimeError("A non-FIRE control unexpectedly served the waiting ball")
            observation = restore_recipe(env, recipe)
            replay = []
            for action in mixed_actions:
                observation, reward, done, _ = env.step(action)
                replay.append((observation_hash(observation), reward, done, ball_state(env)))
            if reference != replay:
                raise RuntimeError("Durable state replay differs from untouched continuation")
            observation = restore_recipe(env, recipe)
            observation, launch_actions, _ = normalize_launch(env, observation, 8, True)
            policy = TorchPolicy(original, entries["seed2"], 4)
            seed_external(seed + 1000000)
            contexts, pixels, hits = set(), 0, 0
            for _ in range(500):
                observation, reward, done, _ = env.step(policy.act(observation, .001))
                b = ball_state(env, True)
                history.append(dict(ball=b, reward=reward, lives=env.status()["lives"]))
                context = classify_context(history)
                if context:
                    contexts.add(context)
                if b["ram_present"] and 100 < b["y"] < 180 and 2 <= b["x"] <= 154:
                    x, y = b["x"], b["y"]
                    roi = env.rgb()[y - 2:y + 6, x - 2:x + 4]
                    pixels += 1
                    hits += int(np.any(np.all(roi == [200, 72, 72], axis=-1)))
                if done:
                    break
            if not {"active_recent_reward", "active_no_recent_reward"} <= contexts or pixels < 10 or hits / pixels < .98:
                raise RuntimeError(f"Detector validation seed={seed}, contexts={sorted(contexts)}, pixel matches={hits}/{pixels}")
            checks.append(dict(seed=seed, waiting_noop=True, durable_untouched_replay=True,
                               launch_decisions=len(launch_actions), active_contexts=sorted(contexts),
                               ball_pixel_checks=pixels, ball_pixel_matches=hits))
        finally:
            env.close()
    write_json(args.output / "detector-validation.json", dict(passed=True, checks=checks,
        environment=validation["environment"], dependencies=dependency_report(), snapshot_restore_method=RESTORE_METHOD,
        detector=dict(ball_x_ram=99, ball_y_ram=101, visible_y_range=[1, 187], pixel_offset=[-49, 9],
                      active_requires_visible_pixels=True, heldout_validation_seeds=[49005, 49009]),
        source="https://github.com/k4ntz/OC_Atari/blob/master/ocatari/ram/breakout.py",
        limitation="ROM-specific detector, validated on the recorded ROM; ambiguous transition states are unclassified"))


def load_plan(args: Any) -> Tuple[Dict[str, Any], Dict[str, Any], Experiment]:
    plan = json.loads(args.plan.read_text())
    if file_hash(args.manifest) != plan["manifest_sha256"] or file_hash(args.validation) != plan["validation_sha256"]:
        raise ValueError("Current checkpoint manifest or environment validation differs from plan")
    for path, expected in plan["files_sha256"].items():
        if file_hash(Path(path)) != expected:
            raise ValueError("Frozen launch-study input changed: " + path)
    config = json.loads(Path(plan["config_path"]).read_text())
    exp = Experiment.from_dict(config["experiment"])
    return plan, config, exp


def runtime(args: Any, exp: Experiment) -> Tuple[Any, Dict[str, Any], Dict[str, Any]]:
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    entries = load_checkpoints(args.manifest)
    validation = json.loads(args.validation.read_text())
    if not dependency_report()["compatible"]:
        raise ValueError("Use the original-version validated Linux runtime")
    original = load_upstream(args.upstream)
    probe = ALEEnvironment(original, "Breakout", exp.seeds[0].environment, exp.max_frames)
    try:
        if probe.metadata() != validation["environment"]:
            raise ValueError("Study environment differs from real-ALE validation")
        names = ("seed0", "seed2", "seed0-copy", "seed2-copy")
        if any(validation["checkpoint_hashes"][name] != entries[name].sha256 for name in names):
            raise ValueError("Study checkpoints differ from validation")
        policies = {name: TorchPolicy(original, entries[name], 4) for name in names}
        return original, policies, probe.metadata()
    finally:
        probe.close()


def collect_bank(args: Any) -> None:
    from .cli import revision, write_json
    _, config, exp = load_plan(args)
    original, policies, environment = runtime(args, exp)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "snapshots").mkdir()
    started = time.monotonic()
    deadline = started + config["collection_max_seconds"]
    metadata: Dict[str, Any] = dict(status="running", phase="collection", plan_sha256=file_hash(args.plan),
        started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        configuration=config, environment=environment, dependencies=dependency_report(), project=revision(),
        checkpoint_manifest_sha256=file_hash(args.manifest))
    write_json(args.output / "bank-run.json", metadata)
    counts: Dict[str, int] = defaultdict(int)
    try:
        with (args.output / "bank.jsonl").open("x") as stream:
            for condition in exp.conditions:
                source, target = condition.agents
                for seed in exp.seeds:
                    env = ALEEnvironment(original, "Breakout", seed.environment, exp.max_frames)
                    try:
                        observation = env.reset()
                        seed_external(seed.exploration)
                        history = []
                        total_reward, done = 0.0, False
                        for decision in range(exp.tau):
                            if time.monotonic() >= deadline:
                                raise RuntimeError("State-bank collection runtime cap exceeded")
                            action = policies[source].act(observation, exp.epsilon)
                            observation, reward, done, _ = env.step(action)
                            total_reward += reward
                            history.append(dict(ball=ball_state(env, True), reward=reward, lives=env.status()["lives"]))
                            if done:
                                break
                        identity = f"{source}-{seed.environment}"
                        context = classify_context(history, config["recent_window"], config["waiting_window"], config["motion_window"]) if not done else None
                        row = dict(case_id=identity, source=source, target=target, seeds=asdict(seed),
                            source_episode=f"Breakout:launch:{source}:{seed.environment}:{seed.exploration}",
                            eligible=not done, context=context, decisions=env.decisions, prefix_reward=total_reward,
                            status=env.status(), ball=ball_state(env, True), observation_sha256=observation_hash(observation),
                            recent_history=history[-config["waiting_window"]:])
                        if not done:
                            snapshot = Snapshot.capture(env, observation, env.decisions)
                            path = args.output / "snapshots" / (identity + ".pt")
                            save_recipe(env, snapshot, path)
                            row.update(snapshot_file=str(path.relative_to(args.output)), snapshot_sha256=file_hash(path),
                                       native_state_sha256=hashlib.sha256(native_bytes(env)).hexdigest())
                        counts[source + ":" + (context or ("unclassified" if not done else "ineligible"))] += 1
                        stream.write(json.dumps(row, sort_keys=True) + "\n")
                        stream.flush()
                        print(json.dumps(dict(case=identity, context=context, phase="collection")), flush=True)
                    finally:
                        env.close()
        metadata.update(status="complete", elapsed_seconds=time.monotonic() - started,
                        completed_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        bank_sha256=file_hash(args.output / "bank.jsonl"), context_counts=dict(counts),
                        state_selection="all fixed source attempts; no continuation returns evaluated during collection")
    except BaseException as error:
        metadata.update(status="failed", error=str(error), elapsed_seconds=time.monotonic() - started)
        raise
    finally:
        write_json(args.output / "bank-run.json", metadata)


class DigestSink:
    def __init__(self, sink: JsonlSink) -> None:
        self.sink = sink
        self.digest = hashlib.sha256()

    def emit(self, row: Dict[str, Any]) -> None:
        if row["type"] == "step":
            values = [row[k] for k in ("decision", "action", "reward", "lives", "frames", "done", "observation_sha256")]
            self.digest.update(json.dumps(values).encode())
        self.sink.emit(row)


def evaluate_bank(args: Any) -> None:
    from .cli import revision, write_json
    import torch
    _, config, exp = load_plan(args)
    bank_manifest = json.loads((args.bank / "bank-run.json").read_text())
    bank_path = args.bank / "bank.jsonl"
    if (bank_manifest["status"] != "complete" or bank_manifest["bank_sha256"] != file_hash(bank_path)
            or bank_manifest["plan_sha256"] != file_hash(args.plan)):
        raise ValueError("Require the complete bank collected under this exact plan")
    bank = [json.loads(line) for line in bank_path.read_text().splitlines()]
    expected = {f"{c.agents[0]}-{s.environment}": (c.agents, asdict(s)) for c in exp.conditions for s in exp.seeds}
    if len(bank) != len(expected) or len({r["case_id"] for r in bank}) != len(expected):
        raise ValueError("Saved-state bank has missing or duplicated source attempts")
    for row in bank:
        planned = expected.get(row["case_id"])
        if (planned is None or (row["source"], row["target"]) != planned[0] or row["seeds"] != planned[1]
                or (row["eligible"] and classify_context(row["recent_history"], config["recent_window"],
                    config["waiting_window"], config["motion_window"]) != row["context"])):
            raise ValueError("Saved-state identities or pre-handoff category changed")
    original, policies, environment = runtime(args, exp)
    if environment != bank_manifest["environment"]:
        raise ValueError("Bank environment differs from current runtime")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "normalized-snapshots").mkdir()
    started = time.monotonic()
    deadline = started + config["evaluation_max_seconds"]
    checkpoint_hashes = {name: e.sha256 for name, e in load_checkpoints(args.manifest).items() if name in policies}
    metadata: Dict[str, Any] = dict(status="running", phase="continuations", plan_sha256=file_hash(args.plan),
        started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        bank_path=str(args.bank), bank_sha256=file_hash(bank_path), bank_manifest_sha256=file_hash(args.bank / "bank-run.json"),
        environment=environment, configuration=config, checkpoint_hashes=checkpoint_hashes,
        dependencies=dependency_report(), project=revision())
    write_json(args.output / "run.json", metadata)
    sink = JsonlSink(args.output / "records.jsonl", max_bytes=config["storage_budget_bytes"],
                     metadata=dict(launch_plan_sha256=file_hash(args.plan), checkpoint_hashes=checkpoint_hashes))
    control_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    controls, natural, normalized, excluded = 0, 0, 0, 0
    try:
        for row in bank:
            if time.monotonic() >= deadline:
                raise RuntimeError("Continuation runtime cap exceeded")
            if not row["eligible"] or row["context"] is None:
                sink.emit(dict(row, type="excluded", reason="ineligible" if not row["eligible"] else "unclassified"))
                excluded += 1
                continue
            state_path = args.bank / row["snapshot_file"]
            if file_hash(state_path) != row["snapshot_sha256"]:
                raise ValueError("Saved evaluation state changed")
            # Only load trusted local state files whose hashes were fixed by collection.
            payload = torch.load(state_path, map_location="cpu")
            env = ALEEnvironment(original, "Breakout", row["seeds"]["environment"], exp.max_frames)
            try:
                observation = restore_recipe(env, payload)
                if observation_hash(observation) != row["observation_sha256"] or hashlib.sha256(native_bytes(env)).hexdigest() != row["native_state_sha256"]:
                    raise ValueError("Bank snapshot differs from its indexed evaluation state")
                original_snapshot = Snapshot.capture(env, observation, env.decisions)
                stages = ["natural", "standardized_launch"] if row["context"] == "waiting_launch" else ["natural"]
                copy_control = control_counts[(row["source"], row["context"])] < config["copy_controls_per_context"]
                for stage in stages:
                    launch_actions: List[int] = []
                    launch_reward = 0.0
                    if stage == "standardized_launch":
                        observation = original_snapshot.restore(env)
                        observation, launch_actions, launch_reward = normalize_launch(env, observation, config["launch_max_decisions"], True)
                        snapshot = Snapshot.capture(env, observation, env.decisions)
                        path = args.output / "normalized-snapshots" / (row["case_id"] + ".pt")
                        save_recipe(env, snapshot, path)
                    else:
                        snapshot = original_snapshot
                    context = dict(game="Breakout", split=exp.split, epsilon=exp.epsilon, config_sha256=file_hash(Path(json.loads(args.plan.read_text())["config_path"])),
                        case_id=row["case_id"], episode_id=row["case_id"] + ":" + stage,
                        source_episode=row["source_episode"], source=row["source"], target=row["target"],
                        seeds=row["seeds"], controllers=[row["source"], row["target"]],
                        condition="launch-context", schedule_kind="paired", interval=exp.tau, tau=exp.tau, horizon=exp.horizon,
                        category=row["context"], stage=stage, launch_actions=launch_actions, launch_reward=launch_reward)
                    outcomes, hashes = {}, {}
                    branches = [("continue", row["source"]), ("handoff", row["target"])]
                    if copy_control:
                        branches.append(("copy", row["source"] + "-copy"))
                    for branch, controller in branches:
                        observation = snapshot.restore(env)
                        if not torch.equal(torch.get_rng_state(), snapshot.randomness["torch"]):
                            raise RuntimeError("Exploration RNG did not restore")
                        sink.emit(dict(context, type="branch_start", branch=branch, decision=env.decisions,
                            observation_sha256=observation_hash(observation),
                            native_state_sha256=hashlib.sha256(native_bytes(env)).hexdigest(),
                            exploration_rng_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                            ball=ball_state(env)))
                        digest = DigestSink(sink)
                        runner = EvaluationRunner(lambda _: env, policies, digest, deadline=deadline)
                        outcome = runner._rollout(env, observation, exp, dict(context, branch=branch), controller=controller,
                            start=snapshot.decision, horizon=exp.horizon, phase="continuation",
                            previous_controller=row["source"] if branch != "continue" else None)
                        outcomes[branch] = outcome
                        hashes[branch] = digest.digest.hexdigest()
                    if copy_control:
                        if hashes["copy"] != hashes["continue"]:
                            raise RuntimeError("Identical-copy continuation differs in full trajectory")
                        controls += 1
                    sink.emit(dict(context, type="paired", continue_return=outcomes["continue"]["return_"],
                        handoff_return=outcomes["handoff"]["return_"],
                        delta=outcomes["handoff"]["return_"] - outcomes["continue"]["return_"],
                        continue_decisions=outcomes["continue"]["decisions"], handoff_decisions=outcomes["handoff"]["decisions"],
                        trace_sha256=hashes, copy_control=copy_control))
                    if stage == "natural":
                        natural += 1
                    else:
                        normalized += 1
                if copy_control:
                    control_counts[(row["source"], row["context"])] += 1
                print(json.dumps(dict(case=row["case_id"], category=row["context"], phase="evaluated")), flush=True)
            finally:
                env.close()
        metadata.update(status="complete", natural_pairs=natural, normalized_pairs=normalized, excluded=excluded,
                        copy_controls=controls, copy_controls_passed=True, elapsed_seconds=time.monotonic() - started)
    except BaseException as error:
        metadata.update(status="failed", error=str(error), elapsed_seconds=time.monotonic() - started)
        raise
    finally:
        sink.close()
        metadata["records_sha256"] = file_hash(args.output / "records.jsonl")
        write_json(args.output / "run.json", metadata)
