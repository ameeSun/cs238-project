"""Fresh active-play paired evaluation with identical automatic serve handling."""

import argparse
import hashlib
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .cli import revision, write_json
from .config import load_checkpoints
from .equivalence_analysis import equivalence_statistics, planned_count
from .launch_study import ball_state, classify_context, native_bytes, restore_recipe, save_recipe
from .policies import ALEEnvironment, TorchPolicy, dependency_report, load_upstream
from .runner import JsonlSink, observation_hash
from .snapshots import Snapshot, seed_external
from .study import file_hash


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def serve_action(env: Any, observation: Any, policy: Any, epsilon: float) -> Tuple[int, bool]:
    forced = bool(ball_state(env)["absent"])
    return (1 if forced else policy.act(observation, epsilon)), forced


def freeze(config_path: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError("Choose a new immutable plan path")
    config = json.loads(config_path.read_text())
    if (config["horizon"] != 1000 or config["margin"] != 10 or config["epsilon"] != .001
            or config["warmup_min"] != 250 or config["warmup_max"] != 500
            or config["attempts_per_source"] < 2 or config["phase"] not in ("pilot", "final")):
        raise ValueError("Configuration differs from the declared equivalence protocol")
    seeds = [base + i for base in config["source_seed_bases"].values() for i in range(config["attempts_per_source"])]
    if len(set(seeds)) != len(seeds) or min(seeds) < 59000:
        raise ValueError("Require disjoint, fresh source episodes")
    files = list(Path("switching").glob("*.py")) + [config_path, Path("configs/checkpoints.json"),
        Path("docs/breakout-validation-replay.json"), Path("docs/breakout-launch-detector-validation.json"),
        Path("docs/breakout-equivalence-protocol.md")]
    if config["phase"] == "final":
        pilot = Path(config["pilot_planning"])
        evidence = json.loads(pilot.read_text())
        if config["attempts_per_source"] * 2 != evidence["final_attempts"]:
            raise ValueError("Final count differs from the variance-only planning rule")
        files.append(pilot)
    write_json(output, dict(created_utc=utc(), config_path=str(config_path), configuration=config,
        files_sha256={str(p): file_hash(p) for p in sorted(files)}, project=revision(),
        registration="locally hash-frozen before source-state collection; not an external registration"))


def load_plan(path: Path) -> Dict[str, Any]:
    plan = json.loads(path.read_text())
    for name, expected in plan["files_sha256"].items():
        if file_hash(Path(name)) != expected:
            raise ValueError("Frozen equivalence input changed: " + name)
    if json.loads(Path(plan["config_path"]).read_text()) != plan["configuration"]:
        raise ValueError("Frozen configuration differs")
    return plan


def runtime() -> Tuple[Any, Dict[str, Any], Dict[str, Any]]:
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not dependency_report()["compatible"]:
        raise ValueError("Use the validated original-dependency Linux image")
    upstream = load_upstream(Path("third_party/atari-agents"))
    entries = load_checkpoints(Path("configs/checkpoints.json"))
    policies = {s: TorchPolicy(upstream, entries[s], 4) for s in ("seed0", "seed2", "seed0-copy")}
    env = ALEEnvironment(upstream, "Breakout", 59000)
    try:
        environment = env.metadata()
        if environment != json.loads(Path("docs/breakout-validation-replay.json").read_text())["environment"]:
            raise ValueError("Environment differs from real-ALE validation")
    finally:
        env.close()
    return upstream, policies, environment


def collect(config: Dict[str, Any], output: Path, plan: Path) -> None:
    import torch
    upstream, policies, environment = runtime()
    output.mkdir(parents=True, exist_ok=False)
    (output / "snapshots").mkdir()
    started = time.monotonic()
    metadata: Dict[str, Any] = dict(status="running", started_utc=utc(), plan_sha256=file_hash(plan),
        environment=environment, dependencies=dependency_report(), project=revision(), configuration=config)
    write_json(output / "run.json", metadata)
    try:
        with (output / "bank.jsonl").open("x") as stream:
            for source, base in config["source_seed_bases"].items():
                for index in range(config["attempts_per_source"]):
                    seed = base + index
                    env = ALEEnvironment(upstream, "Breakout", seed)
                    try:
                        obs = env.reset()
                        seed_external(seed + 1000000)
                        history: List[Dict[str, Any]] = []
                        score, forced_count, done, context = 0.0, 0, False, None
                        for decision in range(1, config["warmup_max"] + 1):
                            if time.monotonic() - started > config["collection_seconds"]:
                                raise RuntimeError("Collection runtime budget exhausted")
                            action, forced = serve_action(env, obs, policies[source], config["epsilon"])
                            obs, reward, done, _ = env.step(action)
                            score += reward
                            forced_count += forced
                            history.append(dict(ball=ball_state(env, True), reward=reward, lives=env.status()["lives"]))
                            if done:
                                break
                            if decision >= config["warmup_min"]:
                                candidate = classify_context(history)
                                if candidate in ("active_no_recent_reward", "active_recent_reward"):
                                    context = candidate
                                    break
                        identity = f"{source}-{seed}"
                        row = dict(case_id=identity, source=source, source_episode=f"Breakout:equivalence:{identity}",
                            environment_seed=seed, exploration_seed=seed + 1000000, eligible=context is not None,
                            context=context, prefix_reward=score, forced_serve_decisions=forced_count,
                            decisions=env.decisions, status=env.status(), recent_history=history[-30:],
                            observation_sha256=observation_hash(obs),
                            rng_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                            exclusion="terminated" if done else "no_active_state" if context is None else None)
                        if context:
                            path = output / "snapshots" / (identity + ".pt")
                            save_recipe(env, Snapshot.capture(env, obs, env.decisions), path)
                            row.update(snapshot_file=str(path.relative_to(output)), snapshot_sha256=file_hash(path),
                                native_sha256=hashlib.sha256(native_bytes(env)).hexdigest())
                        stream.write(json.dumps(row, sort_keys=True) + "\n")
                        stream.flush()
                        if (index + 1) % 10 == 0:
                            print(json.dumps(dict(phase="collection", source=source, completed=index + 1)), flush=True)
                    finally:
                        env.close()
        metadata.update(status="complete", completed_utc=utc(), elapsed_seconds=time.monotonic() - started,
                        bank_sha256=file_hash(output / "bank.jsonl"))
    except BaseException as error:
        metadata.update(status="failed", error=str(error))
        raise
    finally:
        write_json(output / "run.json", metadata)


TRACE_FIELDS = ("t", "action", "forced_serve", "ball_absent_before", "ball_ram_y_before", "reward", "observation_sha256", "frames", "lives", "done")


def trace_update(digest: Any, row: Dict[str, Any]) -> None:
    digest.update(json.dumps({key: row[key] for key in TRACE_FIELDS}, sort_keys=True).encode())


def rollout(env: Any, obs: Any, policy: Any, config: Dict[str, Any], sink: Any,
            identity: str, branch: str, deadline: float) -> Dict[str, Any]:
    import torch
    start = dict(type="branch_start", case_id=identity, branch=branch, observation_sha256=observation_hash(obs),
        native_sha256=hashlib.sha256(native_bytes(env)).hexdigest(), status=env.status(), decisions=env.decisions,
        rng_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest())
    sink.emit(start)
    digest, total, forced_count = hashlib.sha256(), 0.0, 0
    for t in range(1, config["horizon"] + 1):
        if time.monotonic() > deadline:
            raise RuntimeError("Evaluation runtime budget exhausted")
        ball_y = int(env.wrapped.ale.getRAM()[101])
        action, forced = serve_action(env, obs, policy, config["epsilon"])
        obs, reward, done, _ = env.step(action)
        status = env.status()
        row = dict(type="step", case_id=identity, branch=branch, t=t, action=action, forced_serve=forced,
            ball_absent_before=ball_y == 0, ball_ram_y_before=ball_y,
            reward=reward, observation_sha256=observation_hash(obs),
            frames=status["frames"], lives=status["lives"], done=done,
            termination_reason=status["termination_reason"])
        total += reward
        forced_count += forced
        trace_update(digest, row)
        sink.emit(row)
        if done:
            break
    result = dict(type="branch_end", case_id=identity, branch=branch, return_=total, decisions=t,
                  forced_serve_decisions=forced_count, status=env.status(), trace_sha256=digest.hexdigest())
    sink.emit(result)
    return result


def evaluate(config: Dict[str, Any], bank_dir: Path, output: Path, plan: Path) -> None:
    import torch
    upstream, policies, environment = runtime()
    bank_meta = json.loads((bank_dir / "run.json").read_text())
    if bank_meta["status"] != "complete" or bank_meta["bank_sha256"] != file_hash(bank_dir / "bank.jsonl"):
        raise ValueError("Require complete unchanged state bank")
    bank = [json.loads(x) for x in (bank_dir / "bank.jsonl").read_text().splitlines()]
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    metadata: Dict[str, Any] = dict(status="running", started_utc=utc(), environment=environment, plan_sha256=file_hash(plan),
        bank_sha256=file_hash(bank_dir / "bank.jsonl"), configuration=config, dependencies=dependency_report(), project=revision())
    write_json(output / "run.json", metadata)
    sink = JsonlSink(output / "records.jsonl", max_bytes=3 * 1024 ** 3)
    counts = {"seed0": 0, "seed2": 0}
    try:
        with (output / "paired.jsonl").open("x") as pairs:
            for row in bank:
                if not row["eligible"]:
                    continue
                path = bank_dir / row["snapshot_file"]
                if file_hash(path) != row["snapshot_sha256"]:
                    raise ValueError("Saved state changed")
                payload = torch.load(path, map_location="cpu")
                env = ALEEnvironment(upstream, "Breakout", row["environment_seed"])
                try:
                    outcomes = {}
                    copy_control = counts[row["source"]] < config["copies_per_source"]
                    for branch in (["seed0", "seed2", "seed0-copy"] if copy_control else ["seed0", "seed2"]):
                        obs = restore_recipe(env, payload)
                        if observation_hash(obs) != row["observation_sha256"] or hashlib.sha256(native_bytes(env)).hexdigest() != row["native_sha256"]:
                            raise ValueError("Restored state differs from indexed state")
                        outcomes[branch] = rollout(env, obs, policies[branch], config, sink, row["case_id"], branch,
                                                   started + config["evaluation_seconds"])
                    if copy_control and outcomes["seed0"]["trace_sha256"] != outcomes["seed0-copy"]["trace_sha256"]:
                        raise RuntimeError("Identical policy trajectory mismatch")
                    record = dict(case_id=row["case_id"], source=row["source"], source_episode=row["source_episode"],
                        snapshot_sha256=row["snapshot_sha256"], returns={b: o["return_"] for b, o in outcomes.items()},
                        delta=outcomes["seed0"]["return_"] - outcomes["seed2"]["return_"],
                        copy_control=copy_control, trace_sha256={b: o["trace_sha256"] for b, o in outcomes.items()})
                    pairs.write(json.dumps(record, sort_keys=True) + "\n")
                    pairs.flush()
                    counts[row["source"]] += 1
                    if sum(counts.values()) % 10 == 0:
                        print(json.dumps(dict(phase="continuations", completed=sum(counts.values()))), flush=True)
                finally:
                    env.close()
        sink.close()
        metadata.update(status="complete", completed_utc=utc(), elapsed_seconds=time.monotonic() - started,
            records_sha256=file_hash(output / "records.jsonl"), paired_sha256=file_hash(output / "paired.jsonl"), eligible_counts=counts)
    except BaseException as error:
        sink.close()
        metadata.update(status="failed", error=str(error))
        raise
    finally:
        write_json(output / "run.json", metadata)


def audit(root: Path, config: Dict[str, Any]) -> List[Dict[str, Any]]:
    bank = [json.loads(x) for x in (root / "bank/bank.jsonl").read_text().splitlines()]
    bmeta, emeta = [json.loads((root / name / "run.json").read_text()) for name in ("bank", "evaluation")]
    if (bmeta["status"] != "complete" or emeta["status"] != "complete"
            or bmeta["bank_sha256"] != file_hash(root / "bank/bank.jsonl") or emeta["bank_sha256"] != bmeta["bank_sha256"]
            or bmeta["completed_utc"] > emeta["started_utc"] or bmeta["environment"] != emeta["environment"]
            or bmeta["plan_sha256"] != emeta["plan_sha256"] or bmeta["configuration"] != config or emeta["configuration"] != config
            or emeta["records_sha256"] != file_hash(root / "evaluation/records.jsonl")
            or emeta["paired_sha256"] != file_hash(root / "evaluation/paired.jsonl")):
        raise ValueError("Incomplete or changed execution provenance")
    expected = {f"{s}-{base+i}" for s, base in config["source_seed_bases"].items() for i in range(config["attempts_per_source"])}
    if {r["case_id"] for r in bank} != expected or len(bank) != len(expected):
        raise ValueError("Missing or duplicate source attempt")
    states = {r["case_id"]: r for r in bank if r["eligible"]}
    for r in bank:
        if (r["case_id"] != f'{r["source"]}-{r["environment_seed"]}'
                or r["exploration_seed"] != r["environment_seed"] + 1000000
                or r["source_episode"] != f'Breakout:equivalence:{r["case_id"]}'
                or r["eligible"] != (r["context"] in ("active_recent_reward", "active_no_recent_reward"))):
            raise ValueError("Source episode identity or eligibility changed")
    for r in states.values():
        if (r["context"] not in ("active_recent_reward", "active_no_recent_reward")
                or classify_context(r["recent_history"]) != r["context"]
                or not config["warmup_min"] <= r["decisions"] <= config["warmup_max"]):
            raise ValueError("Saved state is outside the declared active-play distribution")
    pairs = [json.loads(x) for x in (root / "evaluation/paired.jsonl").read_text().splitlines()]
    if len(pairs) != len(states) or {r["case_id"] for r in pairs} != set(states):
        raise ValueError("Paired outcome coverage differs from eligible states")
    if [r["case_id"] for r in pairs] != [r["case_id"] for r in bank if r["eligible"]]:
        raise ValueError("Paired case ordering differs from the frozen bank")
    starts, ends = {}, {}
    current = None
    with (root / "evaluation/records.jsonl").open() as trace_stream:
        for line in trace_stream:
            r = json.loads(line)
            key = r["case_id"], r["branch"]
            if r["type"] == "branch_start":
                if current is not None or key in starts or r["case_id"] not in states:
                    raise ValueError("Unexpected branch start")
                current, total, n, forced, done, digest = key, 0.0, 0, 0, False, hashlib.sha256()
                starts[key] = r
                last_frames, last_lives = r["status"]["frames"], r["status"]["lives"]
            elif r["type"] == "step":
                if (current != key or done or r["t"] != n + 1 or r["t"] > config["horizon"]
                        or r["action"] not in (0, 1, 2, 3) or not math.isfinite(r["reward"])
                        or r["forced_serve"] != r["ball_absent_before"]
                        or r["ball_absent_before"] != (r["ball_ram_y_before"] == 0)
                        or (r["forced_serve"] and r["action"] != 1)
                        or not 0 < r["frames"] - last_frames <= 4 or r["lives"] > last_lives):
                    raise ValueError("Invalid continuation boundary, serve, timing, or reward")
                total += r["reward"]
                n += 1
                forced += r["forced_serve"]
                done = r["done"]
                last_frames, last_lives = r["frames"], r["lives"]
                trace_update(digest, r)
            elif r["type"] == "branch_end":
                if (current != key or (n != config["horizon"] and not done) or r["return_"] != total
                        or r["decisions"] != n or r["forced_serve_decisions"] != forced
                        or r["trace_sha256"] != digest.hexdigest()):
                    raise ValueError("Incomplete or inconsistent branch outcome")
                ends[key], current = r, None
            else:
                raise ValueError("Unknown trace event")
    required = set()
    source_counts = {"seed0": 0, "seed2": 0}
    for p in pairs:
        state = states[p["case_id"]]
        copy_expected = source_counts[state["source"]] < config["copies_per_source"]
        source_counts[state["source"]] += 1
        branches = ["seed0", "seed2", "seed0-copy"] if copy_expected else ["seed0", "seed2"]
        if (p["copy_control"] != copy_expected or set(p["returns"]) != set(branches)
                or p["source"] != state["source"] or p["source_episode"] != state["source_episode"]
                or p["snapshot_sha256"] != state["snapshot_sha256"]):
            raise ValueError("Invalid source identity or copy assignment")
        reference = None
        for b in branches:
            key = p["case_id"], b
            required.add(key)
            start, end = starts[key], ends[key]
            signature = {k: start[k] for k in ("observation_sha256", "native_sha256", "status", "decisions", "rng_sha256")}
            if (start["observation_sha256"] != state["observation_sha256"] or start["native_sha256"] != state["native_sha256"]
                    or start["status"] != state["status"] or start["decisions"] != state["decisions"]
                    or start["rng_sha256"] != state["rng_sha256"]
                    or (reference is not None and reference != signature)
                    or p["returns"][b] != end["return_"] or p["trace_sha256"][b] != end["trace_sha256"]):
                raise ValueError("Paired starting state, RNG, or result differs")
            reference = signature
        if copy_expected and p["trace_sha256"]["seed0"] != p["trace_sha256"]["seed0-copy"]:
            raise ValueError("Identical-copy mismatch")
        if p["delta"] != p["returns"]["seed0"] - p["returns"]["seed2"]:
            raise ValueError("Paired difference has wrong sign")
    if current is not None or set(starts) != required or set(ends) != required:
        raise ValueError("Missing or orphaned branch")
    return pairs


def analyze(root: Path, plan: Path, output: Path) -> None:
    frozen = load_plan(plan)
    config = frozen["configuration"]
    pairs = audit(root, config)
    output.mkdir(parents=True, exist_ok=False)
    if config["phase"] == "pilot":
        report = planned_count(pairs, 2 * config["attempts_per_source"])
        meta = json.loads((root / "evaluation/run.json").read_text())
        report.update(evaluation_seconds=meta["elapsed_seconds"], copy_controls_passed=True,
                      pilot_plan_sha256=file_hash(plan), records_sha256=meta["records_sha256"])
        write_json(output / "pilot-planning.json", report)
        print(json.dumps(report, indent=2), flush=True)
    else:
        report = equivalence_statistics(pairs, config["margin"])
        bank = [json.loads(x) for x in (root / "bank/bank.jsonl").read_text().splitlines()]
        report.update(coverage={s: dict(attempted=sum(r["source"] == s for r in bank),
            eligible=sum(r["source"] == s and r["eligible"] for r in bank)) for s in ("seed0", "seed2")},
            audit_passed=True, plan_sha256=file_hash(plan),
            copy_controls=sum(r["copy_control"] for r in pairs))
        write_json(output / "equivalence-report.json", report)
        print(json.dumps(report, indent=2), flush=True)
    for src, dest in ((root / "bank/bank.jsonl", "bank.jsonl"), (root / "bank/run.json", "bank-metadata.json"),
                      (root / "evaluation/paired.jsonl", "paired.jsonl"), (root / "evaluation/run.json", "evaluation-metadata.json"),
                      (plan, "frozen-plan.json")):
        shutil.copyfile(src, output / dest)
    names = sorted(p.name for p in output.iterdir())
    write_json(output / "bundle.json", dict(files_sha256={n: file_hash(output / n) for n in names}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "run", "analyze", "reproduce"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.config, args.output)
    elif args.command == "run":
        config = load_plan(args.plan)["configuration"]
        args.output.mkdir(parents=True, exist_ok=False)
        state: Dict[str, Any] = dict(status="running", started_utc=utc(), phase="collection", plan_sha256=file_hash(args.plan))
        write_json(args.output / "run.json", state)
        try:
            collect(config, args.output / "bank", args.plan)
            load_plan(args.plan)
            state["phase"] = "continuations"
            write_json(args.output / "run.json", state)
            evaluate(config, args.output / "bank", args.output / "evaluation", args.plan)
            state["phase"] = "audit_and_analysis"
            write_json(args.output / "run.json", state)
            analyze(args.output, args.plan, args.output / "analysis")
            state.update(status="complete", phase="complete", completed_utc=utc())
        except BaseException as error:
            state.update(status="failed", error=str(error))
            raise
        finally:
            write_json(args.output / "run.json", state)
    elif args.command == "analyze":
        analyze(args.run, args.plan, args.output)
    else:
        bundle = json.loads((args.output / "bundle.json").read_text())
        for name, expected in bundle["files_sha256"].items():
            if file_hash(args.output / name) != expected:
                raise ValueError("Portable bundle changed: " + name)
        pairs = [json.loads(x) for x in (args.output / "paired.jsonl").read_text().splitlines()]
        saved = json.loads((args.output / "equivalence-report.json").read_text())
        result = equivalence_statistics(pairs)
        if any(saved[k] != value for k, value in result.items()):
            raise ValueError("Recomputed equivalence statistics differ")
        print(json.dumps(dict(numerical_reproduction="passed", states=len(pairs), emulator_audit_repeated=False)))


if __name__ == "__main__":
    main()
