"""Three frozen policies evaluated through the original matched-state helpers."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
import multiprocessing
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

from . import recovery_study as original_study
from .cli import revision, write_json
from .config import load_checkpoints
from .equivalence_study import utc
from .launch_study import native_bytes, restore_recipe
from .policies import ALEEnvironment, TorchPolicy, dependency_report, load_upstream
from .runner import JsonlSink, observation_hash
from .study import file_hash


AGENTS = ("seed0", "seed1", "seed2")
PAIRS = tuple(combinations(AGENTS, 2))


@dataclass(frozen=True)
class Branch:
    name: str
    legacy: str
    roles: Tuple[str, str]


def solo(agent: str) -> str:
    return "solo-" + agent


def switching(pair: Tuple[str, str], interval: int, start: str) -> str:
    return f"k{interval}-{pair[0]}-{pair[1]}-start-{start}"


def branches(source: str) -> List[Branch]:
    if source not in AGENTS:
        raise ValueError("Unknown source policy")
    result = [Branch(solo(a), "solo0", (a, a)) for a in AGENTS]
    for pair in PAIRS:
        if source in pair:
            for interval in (1, 100):
                for index, start in enumerate(pair):
                    result.append(Branch(switching(pair, interval, start), f"k{interval}-start{2*index}", pair))
    return result


def actual_controller(branch: Branch, decision: int) -> str:
    legacy = original_study.controller(branch.legacy, decision)
    return branch.roles[0 if legacy == "seed0" else 1]


def role_policies(policies: Dict[str, Any], branch: Branch) -> Dict[str, Any]:
    return {"seed0": policies[branch.roles[0]], "seed2": policies[branch.roles[1]]}


class BranchSink:
    """Translate internal legacy roles at the boundary; never mutate their globals."""

    def __init__(self, downstream: Any, branch: Branch) -> None:
        self.downstream, self.branch = downstream, branch

    def emit(self, record: Dict[str, Any]) -> None:
        row = dict(record, branch=self.branch.name, roles=list(self.branch.roles))
        if "controller" in row:
            row["controller"] = self.branch.roles[0 if row["controller"] == "seed0" else 1]
        self.downstream.emit(row)


def freeze(config_path: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    config = json.loads(config_path.read_text())
    expected = dict(agents=list(AGENTS), warmup_min=250, warmup_max=1000, approach_y=140,
        large_gap_pixels=24, endpoint_horizon=100, continuation_horizon=200, epsilon=.001,
        bootstrap_repetitions=20000, bootstrap_seed=2026, workers=2)
    controls = config["phase"] == "controls"
    if config["phase"] not in ("controls", "final") or any(config[k] != v for k, v in expected.items()):
        raise ValueError("Configuration differs from the declared panel protocol")
    expected_bases = dict(zip(AGENTS, (129000, 129100, 129200) if controls else (130000, 131000, 132000)))
    if config["attempts_per_source"] != (2 if controls else 100) or config["source_seed_bases"] != expected_bases:
        raise ValueError("Incorrect fixed source cohort")
    files = list(Path("switching").glob("*.py")) + [config_path, Path("configs/checkpoints.json"),
        Path("docs/breakout-recovery-panel-protocol.md"), Path("docs/breakout-recovery-protocol.md"),
        Path("tests/test_recovery_panel.py"), Path("docs/breakout-validation-replay.json"),
        Path("docs/breakout-launch-detector-validation.json")]
    write_json(output, dict(created_utc=utc(), config_path=str(config_path), configuration=config,
        files_sha256={str(p): file_hash(p) for p in sorted(files)}, project=revision(),
        registration="Local hash freeze before pilot or final source collection; not external registration"))


def runtime() -> Tuple[Any, Dict[str, Any], Dict[str, Any]]:
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not dependency_report()["compatible"]:
        raise ValueError("Require validated original-dependency Linux runtime")
    upstream = load_upstream(Path("third_party/atari-agents"))
    entries = load_checkpoints(Path("configs/checkpoints.json"))
    policies = {a: TorchPolicy(upstream, entries[a], 4) for a in AGENTS}
    env = ALEEnvironment(upstream, "Breakout", 129000)
    try:
        environment = env.metadata()
        if environment != json.loads(Path("docs/breakout-validation-replay.json").read_text())["environment"]:
            raise ValueError("Environment differs from real-ALE validation")
    finally:
        env.close()
    return upstream, policies, environment


def collect_shard(config: Dict[str, Any], source: str, begin: int, end: int,
                  output_name: str, deadline: float) -> Dict[str, Any]:
    output = Path(output_name)
    output.mkdir(parents=True, exist_ok=False)
    (output / "snapshots").mkdir()
    upstream, policies, environment = runtime()
    sink = JsonlSink(output / "records.jsonl", max_bytes=config["max_bytes_per_source"], metadata={"source": source})
    started = time.monotonic()
    metadata: Dict[str, Any] = dict(status="running", source=source, begin=begin, end=end,
        environment=environment, configuration=config, started_utc=utc())
    write_json(output / "run.json", metadata)
    try:
        with (output / "bank.jsonl").open("x", buffering=1) as bank, (output / "paired.jsonl").open("x", buffering=1) as pairs:
            eligible = 0
            for index in range(begin, end):
                env = ALEEnvironment(upstream, "Breakout", config["source_seed_bases"][source]+index)
                try:
                    row, payload = original_study.source_state(env, policies[source], source, env.seed,
                                                                config, sink, output, deadline)
                    bank.write(json.dumps(row, sort_keys=True)+"\n")
                    if payload is not None:
                        using = policies if config["phase"] == "final" else {
                            a: policies[source] if a == source else policies[source].identical_copy() for a in AGENTS}
                        outcomes = {}
                        for branch in branches(source):
                            obs = restore_recipe(env, payload)
                            if observation_hash(obs) != row["observation_sha256"] or hashlib.sha256(native_bytes(env)).hexdigest() != row["native_sha256"]:
                                raise ValueError("Restored branch differs from indexed state")
                            adapter = BranchSink(sink, branch)
                            adapter.emit(dict(type="branch_start", case_id=row["case_id"],
                                observation_sha256=observation_hash(obs), native_sha256=row["native_sha256"],
                                status=env.status(), decisions=env.decisions))
                            roles = role_policies(using, branch)
                            outcomes[branch.name] = original_study.rollout(env, obs, roles, branch.legacy,
                                config, adapter, row["case_id"], deadline)
                        if config["phase"] == "controls" and len({o["trace_sha256"] for o in outcomes.values()}) != 1:
                            raise ValueError("Identical-copy trajectory mismatch; stop before final collection")
                        pairs.write(json.dumps(dict(row, outcomes=outcomes), sort_keys=True)+"\n")
                        eligible += 1
                    if (index+1) % 10 == 0 or config["phase"] == "controls":
                        print(json.dumps(dict(phase=config["phase"], source=source, shard_begin=begin,
                            attempted=index+1-begin, eligible=eligible, elapsed_seconds=round(time.monotonic()-started, 2))), flush=True)
                finally:
                    env.close()
        metadata.update(status="complete", eligible=eligible, elapsed_seconds=time.monotonic()-started)
    except BaseException as error:
        metadata.update(status="failed", error=str(error))
        raise
    finally:
        sink.close()
        metadata["output_sha256"] = {p.name: file_hash(p) for p in output.iterdir() if p.is_file() and p.name != "run.json"}
        write_json(output / "run.json", metadata)
    return dict(directory=str(output), metadata=metadata)


def read_rows(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def controls_check(output: Path) -> Dict[str, Any]:
    meta = json.loads((output / "run.json").read_text())
    if meta["status"] != "complete" or meta["configuration"]["phase"] != "controls":
        raise ValueError("Require complete independent panel controls")
    if meta["implementation_sha256"] != file_hash(Path(__file__)):
        raise ValueError("Controls used a different panel implementation")
    for name, expected in meta["output_sha256"].items():
        if file_hash(output / name) != expected:
            raise ValueError("Panel control artifact changed")
    rows = read_rows(output / "paired.jsonl")
    expected_seeds = {(a, 129000+100*i+j) for i, a in enumerate(AGENTS) for j in range(2)}
    if len(rows) != 6 or {(r["source"], r["environment_seed"]) for r in rows} != expected_seeds:
        raise ValueError("Require all six distinct control states")
    for row in rows:
        outcomes = row["outcomes"]
        if set(outcomes) != {b.name for b in branches(row["source"])} or len({o["trace_sha256"] for o in outcomes.values()}) != 1:
            raise ValueError("Control branches did not reproduce one trajectory")
        if any(o["handoffs"] < 1 for b, o in outcomes.items() if b.startswith("k100")) or not row["paddle_pixels_verified"]:
            raise ValueError("Controls did not expose handoffs or verify candidate pixels")
    return dict(passed=True, states=6, exact_trajectory_comparisons=60, run_sha256=file_hash(output / "run.json"))


def run(plan_path: Path, output: Path) -> None:
    plan = original_study.load_plan(plan_path)
    config = plan["configuration"]
    controls = None if config["phase"] == "controls" else controls_check(Path(config["controls"]))
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    entries = load_checkpoints(Path("configs/checkpoints.json"))
    metadata: Dict[str, Any] = dict(status="running", started_utc=utc(), configuration=config, controls=controls,
        implementation_sha256=file_hash(Path(__file__)), plan_sha256=file_hash(plan_path), project=revision(),
        checkpoint_hashes={a: entries[a].verify() for a in AGENTS}, dependencies=dependency_report())
    write_json(output / "run.json", metadata)
    chunk = 1 if config["phase"] == "controls" else 50
    jobs = [(source, begin, min(begin+chunk, config["attempts_per_source"])) for source in AGENTS
            for begin in range(0, config["attempts_per_source"], chunk)]
    try:
        completed = []
        if config["phase"] == "controls":
            for source, begin, end in jobs:
                completed.append(collect_shard(config, source, begin, end,
                    str(output / "shards" / f"{source}-{begin:04}"), started+config["max_seconds"]))
        else:
            with ProcessPoolExecutor(max_workers=config["workers"], mp_context=multiprocessing.get_context("spawn")) as pool:
                futures = [pool.submit(collect_shard, config, source, begin, end,
                    str(output / "shards" / f"{source}-{begin:04}"), started+config["max_seconds"]) for source, begin, end in jobs]
                for future in as_completed(futures):
                    completed.append(future.result())
        completed.sort(key=lambda r: (r["metadata"]["source"], r["metadata"]["begin"]))
        if len({json.dumps(r["metadata"]["environment"], sort_keys=True) for r in completed}) != 1:
            raise ValueError("Shard environments differ")
        for filename in ("bank.jsonl", "paired.jsonl"):
            with (output / filename).open("x") as stream:
                for shard in completed:
                    directory = Path(shard["directory"])
                    for row in read_rows(directory / filename):
                        if row["eligible"]:
                            row["snapshot_file"] = str(directory.relative_to(output) / row["snapshot_file"])
                        row["shard"] = str(directory.relative_to(output))
                        stream.write(json.dumps(row, sort_keys=True)+"\n")
        metadata.update(status="complete", completed_utc=utc(), elapsed_seconds=time.monotonic()-started,
            environment=completed[0]["metadata"]["environment"],
            output_sha256={str(p.relative_to(output)): file_hash(p) for p in output.rglob("*")
                if p.is_file() and p.suffix != ".pt" and p != output / "run.json"})
    except BaseException as error:
        metadata.update(status="failed", error=str(error))
        raise
    finally:
        write_json(output / "run.json", metadata)
    if config["phase"] == "controls":
        write_json(output / "controls.json", controls_check(output))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    frozen = sub.add_parser("freeze")
    frozen.add_argument("--config", type=Path, required=True)
    frozen.add_argument("--output", type=Path, required=True)
    execute = sub.add_parser("execute")
    execute.add_argument("--pilot-plan", type=Path, required=True)
    execute.add_argument("--final-plan", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.config, args.output)
    else:
        run(args.pilot_plan, Path("results/breakout-recovery-panel-pilot"))
        run(args.final_plan, Path("results/breakout-recovery-panel-final"))
        from .recovery_panel_analysis import analyze
        analyze(Path("results/breakout-recovery-panel-final"), Path("data/breakout-recovery-panel-final"))


if __name__ == "__main__":
    main()
