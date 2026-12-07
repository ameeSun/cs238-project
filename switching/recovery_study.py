"""Fresh source-balanced matched-state recovery experiment; no policy training."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .cli import revision, write_json
from .config import load_checkpoints
from .equivalence_study import serve_action, utc
from .launch_study import ball_state, native_bytes, restore_recipe, save_recipe
from .policies import ALEEnvironment, TorchPolicy, dependency_report, load_upstream
from .runner import JsonlSink, observation_hash
from .snapshots import Snapshot, seed_external
from .study import file_hash


BRANCHES = ("solo0", "solo2", "k1-start0", "k1-start2", "k100-start0", "k100-start2")


def controller(branch: str, decision: int) -> str:
    if branch in ("solo0", "solo2"):
        return "seed" + branch[-1]
    interval, start = branch.split("-start")
    return "seed" + (start if (decision // int(interval[1:])) % 2 == 0 else str(2-int(start)))


def recovery_outcome(previous: Dict[str, Any], current: Dict[str, Any],
                     initial_lives: int, lives: int, done: bool) -> Optional[str]:
    if lives < initial_lives or done or current["absent"]:
        return "miss"
    if (previous["present"] and current["present"] and min(previous["y"], current["y"]) >= 100
            and current["y"] < previous["y"]):
        return "rebound"
    return None


def crossing(previous: Dict[str, Any], current: Dict[str, Any], same_life: bool, threshold: int) -> bool:
    return bool(same_life and previous["present"] and current["present"]
                and previous["y"] < threshold <= current["y"])


def freeze(config_path: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    config = json.loads(config_path.read_text())
    expected = dict(warmup_min=250, warmup_max=1000, approach_y=140, large_gap_pixels=24,
                    endpoint_horizon=100, continuation_horizon=200, epsilon=.001,
                    bootstrap_repetitions=20000, bootstrap_seed=2026)
    if any(config[k] != v for k, v in expected.items()):
        raise ValueError("Configuration differs from the declared recovery protocol")
    controls = config["phase"] == "controls"
    if config["phase"] not in ("controls", "final") or config["attempts_per_source"] != (4 if controls else 100):
        raise ValueError("Incorrect fixed cohort")
    bases = {"seed0": 119000, "seed2": 119100} if controls else {"seed0": 120000, "seed2": 121000}
    if config["source_seed_bases"] != bases:
        raise ValueError("Incorrect reserved fresh seed ranges")
    files = list(Path("switching").glob("*.py")) + [config_path, Path("configs/checkpoints.json"),
        Path("docs/breakout-recovery-protocol.md"), Path("tests/test_recovery_study.py"),
        Path("docs/breakout-validation-replay.json"), Path("docs/breakout-launch-detector-validation.json")]
    write_json(output, dict(created_utc=utc(), config_path=str(config_path), configuration=config,
        project=revision(), files_sha256={str(p): file_hash(p) for p in sorted(files)},
        registration="Local hash freeze before any fresh source-state collection; not external registration"))


def load_plan(path: Path) -> Dict[str, Any]:
    plan = json.loads(path.read_text())
    for name, expected in plan["files_sha256"].items():
        if file_hash(Path(name)) != expected:
            raise ValueError("Frozen recovery input changed: " + name)
    return plan


def runtime() -> Tuple[Any, Dict[str, Any], Dict[str, Any]]:
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not dependency_report()["compatible"]:
        raise ValueError("Require the original-dependency Linux runtime")
    upstream = load_upstream(Path("third_party/atari-agents"))
    checkpoints = load_checkpoints(Path("configs/checkpoints.json"))
    policies = {a: TorchPolicy(upstream, checkpoints[a], 4) for a in ("seed0", "seed2")}
    env = ALEEnvironment(upstream, "Breakout", 119000)
    try:
        metadata = env.metadata()
        if metadata != json.loads(Path("docs/breakout-validation-replay.json").read_text())["environment"]:
            raise ValueError("Environment differs from validated runtime")
    finally:
        env.close()
    return upstream, policies, metadata


def check_deadline(deadline: float) -> None:
    if time.monotonic() > deadline:
        raise RuntimeError("Recovery study runtime budget exhausted")


def source_state(env: Any, policy: Any, source: str, seed: int, config: Dict[str, Any],
                 sink: Any, directory: Path, deadline: float) -> Tuple[Dict[str, Any], Optional[Any]]:
    identity = f"{source}-{seed}"
    obs = env.reset()
    seed_external(seed+1000000)
    previous = ball_state(env, True)
    lives = env.status()["lives"]
    total, pixel_failures, eligible, done = 0.0, 0, False, False
    recent: List[float] = []
    for decision in range(1, config["warmup_max"]+1):
        check_deadline(deadline)
        action, forced = serve_action(env, obs, policy, config["epsilon"])
        obs, reward, done, _ = env.step(action)
        status, current = env.status(), ball_state(env, True)
        total += reward
        recent.append(float(reward))
        sink.emit(dict(type="prefix", case_id=identity, decision=decision-1, action=action,
                       reward=reward, forced_serve=forced, observation_sha256=observation_hash(obs),
                       done=done, **status))
        if not done and decision >= config["warmup_min"] and crossing(previous, current, lives == status["lives"], config["approach_y"]):
            ram = env.wrapped.ale.getRAM()
            left, right = max(8, int(ram[72])-47), min(152, int(ram[72])-31)
            pixels_ok = bool(right > left and (env.rgb()[190, left:right] == [200, 72, 72]).all())
            if pixels_ok:
                eligible = True
                break
            pixel_failures += 1
        previous, lives = current, status["lives"]
        if done:
            break
    row: Dict[str, Any] = dict(case_id=identity, source=source, environment_seed=seed, exploration_seed=seed+1000000,
        eligible=eligible, decisions=env.decisions, prefix_return=total, recent_reward_10=sum(recent[-10:]),
        candidate_pixel_failures=pixel_failures, status=env.status(),
        exclusion=None if eligible else "terminated" if done else "no_qualifying_approach")
    payload = None
    if eligible:
        gap = abs(current["x"]+1 - (left+right)/2)
        path = directory / "snapshots" / (identity + ".pt")
        payload = save_recipe(env, Snapshot.capture(env, obs, env.decisions), path)
        row.update(gap=gap, large_gap=gap > config["large_gap_pixels"], ball=current, paddle_center=(left+right)/2,
                   paddle_pixels_verified=True, snapshot_file=str(path.relative_to(directory)),
                   snapshot_sha256=file_hash(path), observation_sha256=observation_hash(obs),
                   native_sha256=hashlib.sha256(native_bytes(env)).hexdigest())
    return row, payload


def rollout(env: Any, obs: Any, policies: Dict[str, Any], branch: str, config: Dict[str, Any],
            sink: Any, identity: str, deadline: float) -> Dict[str, Any]:
    first = env.status()
    initial_decisions = env.decisions
    previous = ball_state(env, True)
    result: Dict[str, Any] = dict(outcome=None, resolution_decision=None, handoffs_before_resolution=0)
    digest, total, handoffs, forced_count = hashlib.sha256(), 0.0, 0, 0
    last_controller = controller(branch, 0)
    for t in range(config["continuation_horizon"]):
        check_deadline(deadline)
        agent = controller(branch, t)
        handoffs += int(agent != last_controller)
        last_controller = agent
        action, forced = serve_action(env, obs, policies[agent], config["epsilon"])
        obs, reward, done, _ = env.step(action)
        status = env.status()
        current = ball_state(env, True)
        if result["outcome"] is None:
            outcome = recovery_outcome(previous, current, first["lives"], status["lives"], done)
            if outcome is not None or t+1 == config["endpoint_horizon"]:
                result.update(outcome=outcome or "unresolved", resolution_decision=t+1,
                              handoffs_before_resolution=handoffs)
        row = dict(t=t, action=action, reward=reward, forced_serve=forced,
                   observation_sha256=observation_hash(obs), done=done, ball=current, **status)
        # Ignore controller labels in equality checks: identical weights must produce identical physics.
        digest.update(json.dumps(row, sort_keys=True).encode())
        sink.emit(dict(type="step", case_id=identity, branch=branch, controller=agent, **row))
        total += reward
        forced_count += forced
        previous = current
        if done:
            break
    if result["outcome"] is None:
        raise ValueError("Endpoint never resolved or administratively censored")
    if env.decisions != initial_decisions + t+1:
        raise ValueError("Continuation altered episode timing")
    result.update(success=int(result["outcome"] == "rebound"), return_=total, decisions=t+1,
                  life_losses=first["lives"]-env.status()["lives"], handoffs=handoffs,
                  forced_serve_decisions=forced_count, trace_sha256=digest.hexdigest())
    sink.emit(dict(type="branch_end", case_id=identity, branch=branch, **result))
    return result


def controls_check(directory: Path, implementation_hash: Optional[str] = None) -> Dict[str, Any]:
    metadata = json.loads((directory / "run.json").read_text())
    if metadata["status"] != "complete" or metadata["configuration"]["phase"] != "controls":
        raise ValueError("Require a complete controls run")
    if implementation_hash and metadata["implementation_sha256"] != implementation_hash:
        raise ValueError("Controls used another implementation")
    for filename, digest in metadata["output_sha256"].items():
        if file_hash(directory / filename) != digest:
            raise ValueError("Control output changed")
    rows = [json.loads(line) for line in (directory / "paired.jsonl").read_text().splitlines()]
    if len(rows) != 8 or {r["source"] for r in rows} != {"seed0", "seed2"}:
        raise ValueError("Require all eight control states")
    for row in rows:
        outcomes = row["outcomes"]
        if set(outcomes) != set(BRANCHES) or len({o["trace_sha256"] for o in outcomes.values()}) != 1:
            raise ValueError("Identical-policy control trajectory mismatch")
        if any(outcomes[b]["handoffs"] < 1 for b in BRANCHES if b.startswith("k100")):
            raise ValueError("Copy control did not expose the K=100 handoff")
        if not row["paddle_pixels_verified"]:
            raise ValueError("Candidate paddle pixel check failed")
    return dict(passed=True, states=len(rows), identical_trajectory_comparisons=len(rows)*5,
                run_sha256=file_hash(directory / "run.json"))


def run(plan_path: Path, output: Path) -> None:
    plan = load_plan(plan_path)
    config = plan["configuration"]
    upstream, policies, environment = runtime()
    implementation_hash = file_hash(Path(__file__))
    control_evidence = None if config["phase"] == "controls" else controls_check(Path(config["controls"]), implementation_hash)
    output.mkdir(parents=True, exist_ok=False)
    (output / "snapshots").mkdir()
    started = time.monotonic()
    metadata: Dict[str, Any] = dict(status="running", started_utc=utc(), configuration=config, project=revision(),
        dependencies=dependency_report(), environment=environment, plan_sha256=file_hash(plan_path),
        implementation_sha256=implementation_hash, controls=control_evidence)
    write_json(output / "run.json", metadata)
    sink = JsonlSink(output / "records.jsonl", max_bytes=config["max_bytes"])
    try:
        with (output / "bank.jsonl").open("x", buffering=1) as bank, (output / "paired.jsonl").open("x", buffering=1) as pairs:
            attempted = eligible_count = 0
            for source, base in config["source_seed_bases"].items():
                for index in range(config["attempts_per_source"]):
                    env = ALEEnvironment(upstream, "Breakout", base+index)
                    try:
                        row, payload = source_state(env, policies[source], source, base+index, config,
                                                    sink, output, started+config["max_seconds"])
                        bank.write(json.dumps(row, sort_keys=True)+"\n")
                        attempted += 1
                        if payload is not None:
                            branch_policies = policies if config["phase"] == "final" else {
                                "seed0": policies[source], "seed2": policies[source].identical_copy()}
                            outcomes = {}
                            for branch in BRANCHES:
                                obs = restore_recipe(env, payload)
                                if (observation_hash(obs) != row["observation_sha256"]
                                        or hashlib.sha256(native_bytes(env)).hexdigest() != row["native_sha256"]):
                                    raise ValueError("Branch did not restore the exact indexed state")
                                sink.emit(dict(type="branch_start", case_id=row["case_id"], branch=branch,
                                               observation_sha256=observation_hash(obs), status=env.status(),
                                               native_sha256=row["native_sha256"], decisions=env.decisions))
                                outcomes[branch] = rollout(env, obs, branch_policies, branch, config, sink,
                                                           row["case_id"], started+config["max_seconds"])
                            if config["phase"] == "controls" and len({o["trace_sha256"] for o in outcomes.values()}) != 1:
                                raise ValueError("Stop: identical-copy control failed")
                            pairs.write(json.dumps(dict(row, outcomes=outcomes), sort_keys=True)+"\n")
                            eligible_count += 1
                        if attempted % 10 == 0 or config["phase"] == "controls":
                            print(json.dumps(dict(phase=config["phase"], attempted=attempted, eligible=eligible_count,
                                                  elapsed_seconds=round(time.monotonic()-started, 2))), flush=True)
                    finally:
                        env.close()
        metadata.update(status="complete", completed_utc=utc(), attempted=attempted, eligible=eligible_count,
                        elapsed_seconds=time.monotonic()-started)
    except BaseException as error:
        metadata.update(status="failed", error=str(error))
        raise
    finally:
        sink.close()
        metadata["output_sha256"] = {p.name: file_hash(p) for p in output.iterdir() if p.is_file() and p.name != "run.json"}
        write_json(output / "run.json", metadata)
    if config["phase"] == "controls":
        write_json(output / "controls.json", controls_check(output, implementation_hash))


def contrast(rows: List[Dict[str, Any]], metric: str, baseline: str, repetitions: int,
             rng: Any, alpha: float = .05) -> Dict[str, Any]:
    import numpy as np
    groups = []
    for source in ("seed0", "seed2"):
        x = [(.5*(r["outcomes"]["k1-start0"][metric]+r["outcomes"]["k1-start2"][metric])
              - r["outcomes"][baseline][metric]) for r in rows if r["source"] == source]
        if not x:
            return dict(estimable=False, reason="No eligible source episodes in one source distribution")
        groups.append(np.asarray(x, dtype=float))
    boots = []
    for sample in groups:
        indices = rng.integers(0, len(sample), (repetitions, len(sample)))
        boots.append(sample[indices].mean(axis=1))
    lo, hi = np.quantile((boots[0]+boots[1])/2, [alpha/2, 1-alpha/2])
    return dict(estimable=True, mean_delta=float(.5*(groups[0].mean()+groups[1].mean())),
                ci_low=float(lo), ci_high=float(hi), source_episode_counts=[len(x) for x in groups],
                constant_within_sources=all(bool((x == x[0]).all()) for x in groups))


def statistics(rows: List[Dict[str, Any]], bank: List[Dict[str, Any]], config: Dict[str, Any]) -> Dict[str, Any]:
    import numpy as np
    if len({r["case_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate paired source episode")
    if {r["case_id"] for r in rows} != {r["case_id"] for r in bank if r["eligible"]}:
        raise ValueError("Paired cases differ from eligible bank")
    for row in rows:
        if set(row["outcomes"]) != set(BRANCHES):
            raise ValueError("Incomplete paired branches")
    rng = np.random.default_rng(config["bootstrap_seed"])
    primary = {b: contrast(rows, "success", b, config["bootstrap_repetitions"], rng, alpha=.025) for b in ("solo0", "solo2")}
    descriptive: Dict[str, Any] = {}
    for source in ("all", "seed0", "seed2", "large_gap", "small_gap"):
        subset = rows if source == "all" else [r for r in rows if (r["large_gap"] if source == "large_gap"
                    else not r["large_gap"] if source == "small_gap" else r["source"] == source)]
        descriptive[source] = dict(states=len(subset), source_counts={s: sum(r["source"] == s for r in subset) for s in ("seed0", "seed2")}, branches={})
        for branch in BRANCHES:
            outcomes = [r["outcomes"][branch] for r in subset]
            descriptive[source]["branches"][branch] = dict(states=len(outcomes),
                success_rate=float(np.mean([o["success"] for o in outcomes])) if outcomes else None,
                mean_return=float(np.mean([o["return_"] for o in outcomes])) if outcomes else None,
                unresolved=sum(o["outcome"] == "unresolved" for o in outcomes),
                exposed_before_resolution=sum(o["handoffs_before_resolution"] > 0 for o in outcomes),
                exposed_in_continuation=sum(o["handoffs"] > 0 for o in outcomes))
    secondary = {name: {b: contrast(subset, "success", b, config["bootstrap_repetitions"], rng) for b in ("solo0", "solo2")}
                 for name, subset in (("large_gap", [r for r in rows if r["large_gap"]]),
                                      ("small_gap", [r for r in rows if not r["large_gap"]]))}
    returns = {b: contrast(rows, "return_", b, config["bootstrap_repetitions"], rng) for b in ("solo0", "solo2")}
    return dict(primary=primary, secondary_gap=secondary, secondary_return=returns, descriptive=descriptive,
        eligibility={s: dict(attempted=sum(r["source"] == s for r in bank), eligible=sum(r["source"] == s and r["eligible"] for r in bank)) for s in ("seed0", "seed2")},
        verdict="evidence_of_higher_recovery_than_both_solos" if all(v.get("estimable") and v["ci_low"] > 0 and not v["constant_within_sources"] for v in primary.values()) else "higher_recovery_than_both_solos_not_established",
        primary_intervals="Two-comparison Bonferroni family, 97.5% per contrast; source-stratified paired bootstrap",
        secondary_intervals="Pointwise exploratory 95%; not primary evidence")


def analyze(source: Path, output: Path) -> None:
    metadata = json.loads((source / "run.json").read_text())
    if metadata["status"] != "complete" or metadata["configuration"]["phase"] != "final":
        raise ValueError("Require a complete final recovery study")
    portable = (source / "bundle.json").exists()
    if portable:
        for name, digest in json.loads((source / "bundle.json").read_text())["files_sha256"].items():
            if file_hash(source / name) != digest:
                raise ValueError("Portable bundle changed: " + name)
    for name, digest in metadata["output_sha256"].items():
        if portable and name == "records.jsonl" and not (source / name).exists():
            continue
        if file_hash(source / name) != digest:
            raise ValueError("Study output changed: " + name)
    rows = [json.loads(line) for line in (source / "paired.jsonl").read_text().splitlines()]
    bank = [json.loads(line) for line in (source / "bank.jsonl").read_text().splitlines()]
    config = metadata["configuration"]
    expected = {(s, b+i) for s, b in config["source_seed_bases"].items() for i in range(config["attempts_per_source"])}
    if len(bank) != len(expected) or {(r["source"], r["environment_seed"]) for r in bank} != expected:
        raise ValueError("Incomplete source-episode cohort")
    report = statistics(rows, bank, config)
    output.mkdir(parents=True, exist_ok=True)
    for name in ("bank.jsonl", "paired.jsonl", "run.json"):
        if (source / name).resolve() != (output / name).resolve():
            (output / name).write_bytes((source / name).read_bytes())
    write_json(output / "statistics.json", report)
    write_json(output / "bundle.json", dict(files_sha256={name: file_hash(output / name)
        for name in ("bank.jsonl", "paired.jsonl", "run.json", "statistics.json")},
        excluded="Raw records and durable snapshots stay local; portable reproduction verifies statistics, not raw emulator replay"))
    print(json.dumps(dict(eligibility=report["eligibility"], primary=report["primary"], verdict=report["verdict"])), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    frozen = sub.add_parser("freeze")
    frozen.add_argument("--config", type=Path, required=True)
    frozen.add_argument("--output", type=Path, required=True)
    execute = sub.add_parser("run")
    execute.add_argument("--plan", type=Path, required=True)
    execute.add_argument("--output", type=Path, required=True)
    analysis = sub.add_parser("analyze")
    analysis.add_argument("--source", type=Path, required=True)
    analysis.add_argument("--output", type=Path, required=True)
    pipeline = sub.add_parser("execute")
    pipeline.add_argument("--pilot-plan", type=Path, required=True)
    pipeline.add_argument("--final-plan", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.config, args.output)
    elif args.command == "run":
        run(args.plan, args.output)
    elif args.command == "analyze":
        analyze(args.source, args.output)
    else:
        run(args.pilot_plan, Path("results/breakout-recovery-pilot"))
        run(args.final_plan, Path("results/breakout-recovery-final"))
        analyze(Path("results/breakout-recovery-final"), Path("data/breakout-recovery-final"))


if __name__ == "__main__":
    main()
