"""Unmodified-protocol Seaquest validation and fixed solo calibration."""

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import itertools
import json
import multiprocessing
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

from .cli import revision, write_json
from .config import Condition, EpisodeSeed, Experiment, load_checkpoints
from .equivalence_study import utc
from .policies import ALEEnvironment, TorchPolicy, dependency_report, load_upstream
from .recovery_study import load_plan
from .runner import EvaluationRunner, JsonlSink
from .schedules import Schedule
from .snapshots import seed_external
from .study import file_hash


def oxygen_context(raw: int, y: int, crash: int) -> str:
    if crash != 0 or not 46 < y <= 141 or not 1 <= raw <= 64:
        return "unclassified"
    return "low" if raw <= 16 else "normal"


def features(env: Any, pixels: bool = False) -> Dict[str, Any]:
    ram = env.wrapped.ale.getRAM()
    raw, y, crash = int(ram[102]), int(ram[97])+33, int(ram[105])
    row = dict(oxygen_raw=raw, x=int(ram[70]), y=y, crash=crash, collected_divers_raw=int(ram[62]),
               oxygen_context=oxygen_context(raw, y, crash))
    if pixels:
        count = int((env.rgb()[172, 49:112] == [214, 214, 214]).all(axis=-1).sum())
        row.update(oxygen_white_pixels=count, oxygen_pixel_match=count == min(raw, 63))
    return row


class SeaquestEnvironment(ALEEnvironment):
    def __init__(self, upstream: Any, seed: int, pixel_stride: int = 25) -> None:
        super().__init__(upstream, "Seaquest", seed, 108000)
        self.pixel_stride = pixel_stride
        self.diagnostics: Dict[str, Any] = {}
        self.last_features: Dict[str, Any] = {}

    def reset(self) -> Any:
        obs = super().reset()
        initial = features(self)
        self.diagnostics = dict(first_fire_decision=None, first_movement_decision=None, first_positive_reward_decision=None,
            initial_xy=[initial["x"], initial["y"]], low_oxygen_decisions=0, normal_oxygen_decisions=0,
            unclassified_decisions=0, oxygen_pixel_checks=0, oxygen_pixel_matches=0, positive_reward_decisions=0)
        self.last_features = {}
        return obs

    def step(self, action: int) -> Any:
        before = features(self)
        decision = self.decisions
        result = super().step(action)
        after = features(self, decision % self.pixel_stride == 0)
        d = self.diagnostics
        if action in (1,10,11,12,13,14,15,16,17) and d["first_fire_decision"] is None:
            d["first_fire_decision"] = decision
        if [after["x"],after["y"]] != d["initial_xy"] and d["first_movement_decision"] is None:
            d["first_movement_decision"] = decision
        if result[1] > 0:
            d["positive_reward_decisions"] += 1
            if d["first_positive_reward_decision"] is None:
                d["first_positive_reward_decision"] = decision
        key = {"low": "low_oxygen_decisions", "normal": "normal_oxygen_decisions", "unclassified": "unclassified_decisions"}[before["oxygen_context"]]
        d[key] += 1
        if "oxygen_pixel_match" in after:
            d["oxygen_pixel_checks"] += 1
            d["oxygen_pixel_matches"] += int(after["oxygen_pixel_match"])
        self.last_features = dict(before=before, after=after)
        return result

    def capture(self) -> Dict[str, Any]:
        state = super().capture()
        state["seaquest_diagnostics"] = copy.deepcopy(self.diagnostics)
        state["seaquest_last_features"] = copy.deepcopy(self.last_features)
        return state

    def restore(self, state: Dict[str, Any]) -> None:
        super().restore(state)
        self.diagnostics = copy.deepcopy(state["seaquest_diagnostics"])
        self.last_features = copy.deepcopy(state["seaquest_last_features"])


class FeatureSink:
    def __init__(self, downstream: Any, binding: Dict[str, Any]) -> None:
        self.downstream, self.binding = downstream, binding
        self.episodes: List[Dict[str, Any]] = []
        self.reset_digest()

    def reset_digest(self) -> None:
        self.digest = hashlib.sha256()
        self.actions: List[int] = []

    def emit(self, row: Dict[str, Any]) -> None:
        record = dict(row)
        if record["type"] == "step":
            record["seaquest"] = copy.deepcopy(self.binding["env"].last_features)
            physics = {k: record[k] for k in ("decision", "action", "reward", "lives", "frames", "done", "observation_sha256", "seaquest")}
            self.digest.update(json.dumps(physics, sort_keys=True).encode())
            self.actions.append(record["action"])
        elif record["type"] == "episode":
            record["diagnostics"] = copy.deepcopy(self.binding["env"].diagnostics)
            self.episodes.append(record)
        self.downstream.emit(record)


def runtime(config: Dict[str, Any], agents: List[str]) -> Tuple[Any, Dict[str, Any], Dict[str, Any]]:
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not dependency_report()["compatible"]:
        raise ValueError("Use the original-dependency Linux image")
    original = load_upstream(Path("third_party/atari-agents"))
    entries = load_checkpoints(Path(config["manifest"]))
    if any((entries[a].game, entries[a].training_seed, entries[a].step) != ("Seaquest", int(a[-1]), 50000000) for a in agents):
        raise ValueError("Require the three declared final Seaquest runs")
    probe = SeaquestEnvironment(original, config["control_seed_start"], config["pixel_stride"])
    try:
        obs = probe.reset()
        environment = probe.metadata()
        if environment != json.loads(Path("docs/seaquest-environment-probe.json").read_text()):
            raise ValueError("ROM or environment differs from setup probe")
        policies = {a: TorchPolicy(original, entries[a], probe.wrapped.action_space.n) for a in agents}
        with torch.inference_mode():
            for policy in policies.values():
                q = policy.model(obs)
                if tuple(q.shape) != (1,18) or not torch.isfinite(q).all() or policy.model.training:
                    raise ValueError("Invalid Seaquest network inference")
    finally:
        probe.close()
    return original, policies, environment


def freeze(config_path: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    config = json.loads(config_path.read_text())
    expected = dict(game="Seaquest", agents=["seed0","seed1","seed2"], episodes_per_policy=25, episode_seed_start=150000,
        control_seed_start=149000, epsilon=.001, max_frames=108000, control_horizon=1100,
        copy_intervals=[1,10,100,1000], mandatory_copy_intervals=[1,10,100], replay_prefix=100,
        pixel_stride=25, workers=2, shard_size=5, bootstrap_repetitions=20000, bootstrap_seed=2026,
        screening_min_median_return=1000, screening_min_positive_episodes=20, screening_min_reach_1000=20)
    if any(config[k] != v for k,v in expected.items()):
        raise ValueError("Configuration differs from the fixed Seaquest pilot")
    entries = load_checkpoints(Path(config["manifest"]))
    if len({entries[a].training_seed for a in config["agents"]}) != 3 or len({entries[a].sha256 for a in config["agents"]}) != 3:
        raise ValueError("Require three independent candidate checkpoints")
    files = list(Path("switching").glob("*.py")) + [config_path, Path(config["manifest"]), Path("docs/seaquest-pilot-protocol.md"),
        Path("docs/seaquest-environment-probe.json"), Path("docs/seaquest-oxygen-validation.json"), Path("tests/test_seaquest_pilot.py")]
    write_json(output, dict(created_utc=utc(), configuration=config, project=revision(),
        files_sha256={str(p): file_hash(p) for p in sorted(files)}, registration="Local freeze before model controls or solo calibration outcomes"))


def controls(config: Dict[str, Any], output: Path, deadline: float) -> Dict[str, Any]:
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    environment = None
    for index, agent in enumerate(config["agents"]):
        original, policies, environment = runtime(config, [agent])
        policies[agent+"-copy"] = policies[agent].identical_copy()
        binding: Dict[str, Any] = {}
        def factory(seed: int) -> SeaquestEnvironment:
            env = SeaquestEnvironment(original, seed, config["pixel_stride"])
            binding["env"] = env
            return env
        raw = JsonlSink(output / (agent+"-records.jsonl"), max_bytes=config["max_bytes_per_shard"])
        sink = FeatureSink(raw, binding)
        runner = EvaluationRunner(factory, policies, sink, deadline=deadline)
        seed = EpisodeSeed(config["control_seed_start"]+index, config["control_seed_start"]+index+1000000,
                           config["control_seed_start"]+index+2000000)
        exp = Experiment("Seaquest", "pilot", (seed,), (Condition(agent,"solo",(agent,)),), epsilon=config["epsilon"])
        baseline_hash, baseline_actions = None, []
        comparisons = {}
        try:
            for interval in (0, *config["copy_intervals"]):
                env = factory(seed.environment)
                try:
                    obs = env.reset()
                    seed_external(seed.exploration)
                    sink.reset_digest()
                    condition = Condition(f"{agent}-copy-K{interval}", "periodic" if interval else "solo",
                        (agent,agent+"-copy") if interval else (agent,), interval=interval or 1000)
                    context = dict(game="Seaquest", split="pilot", epsilon=config["epsilon"], condition=condition.name,
                        schedule_kind=condition.kind, interval=condition.interval, controllers=list(condition.agents),
                        seeds=asdict(seed), episode_id=condition.name, config_sha256=exp.digest())
                    runner._rollout(env, obs, exp, context, schedule=Schedule(condition, seed.schedule),
                                    horizon=config["control_horizon"], phase="validation")
                    if not interval:
                        baseline_hash, baseline_actions = sink.digest.hexdigest(), list(sink.actions)
                    else:
                        if sink.digest.hexdigest() != baseline_hash:
                            raise ValueError("Seaquest identical-copy trajectory mismatch")
                        exposed = len(sink.actions) > interval
                        comparisons[str(interval)] = dict(trace_equal=True, exposed=exposed, decisions=len(sink.actions), passed=True if exposed else None)
                        if interval in config["mandatory_copy_intervals"] and not exposed:
                            raise ValueError("Mandatory control ended before its handoff")
                finally:
                    env.close()
            prefix = config["replay_prefix"]
            if len(baseline_actions) <= prefix:
                raise ValueError("Control cannot reach snapshot prefix")
            replay = runner.verify_replay(seed.environment, seed.exploration, baseline_actions[:prefix], baseline_actions[prefix:])
            results[agent] = dict(copy=comparisons, replay=replay, startup=sink.episodes[0]["diagnostics"],
                                  control_return=sink.episodes[0]["return_"], baseline_decisions=len(baseline_actions))
            print(json.dumps(dict(phase="controls", agent=agent, copies=comparisons, replay=replay)), flush=True)
        finally:
            raw.close()
    report = dict(passed=True, agents=results, environment=environment,
                  file_sha256={p.name:file_hash(p) for p in output.glob("*-records.jsonl")})
    write_json(output / "validation.json", report)
    return report


def calibration_shard(config: Dict[str, Any], agent: str, begin: int, end: int,
                      output_name: str, deadline: float) -> Dict[str, Any]:
    output = Path(output_name)
    output.mkdir(parents=True, exist_ok=False)
    original, policies, environment = runtime(config, [agent])
    binding: Dict[str, Any] = {}
    def factory(seed: int) -> SeaquestEnvironment:
        env = SeaquestEnvironment(original, seed, config["pixel_stride"])
        binding["env"] = env
        return env
    raw = JsonlSink(output / "records.jsonl", max_bytes=config["max_bytes_per_shard"])
    sink = FeatureSink(raw, binding)
    started = time.monotonic()
    metadata: Dict[str, Any] = dict(status="running", agent=agent, begin=begin, end=end, environment=environment)
    write_json(output / "run.json", metadata)
    try:
        for index in range(begin,end):
            value = config["episode_seed_start"]+index
            exp = Experiment("Seaquest","calibration",(EpisodeSeed(value,value+1000000,value+2000000),),
                             (Condition(agent,"solo",(agent,)),), epsilon=config["epsilon"])
            EvaluationRunner(factory, policies, sink, deadline=deadline).run(exp)
            print(json.dumps(dict(phase="calibration",agent=agent,episode=index+1,
                                  elapsed_shard_seconds=round(time.monotonic()-started,2))),flush=True)
        metadata.update(status="complete", elapsed_seconds=time.monotonic()-started, episodes=sink.episodes)
    except BaseException as error:
        metadata.update(status="failed", error=str(error))
        raise
    finally:
        raw.close()
        metadata["records_sha256"] = file_hash(output / "records.jsonl")
        write_json(output / "run.json", metadata)
    return dict(directory=str(output), metadata=metadata)


def screening(values: List[Dict[str, Any]], config: Dict[str, Any]) -> Dict[str, Any]:
    import statistics
    median = statistics.median(r["return_"] for r in values)
    positive = sum(r["return_"] > 0 for r in values)
    reach = sum(r["decisions"] >= 1000 for r in values)
    return dict(median_return=median, positive_episodes=positive, episodes_reaching_1000=reach,
        usable=median >= config["screening_min_median_return"] and positive >= config["screening_min_positive_episodes"] and reach >= config["screening_min_reach_1000"])


def statistics(rows: List[Dict[str, Any]], config: Dict[str, Any]) -> Dict[str, Any]:
    import numpy as np
    expected = {(a,config["episode_seed_start"]+i) for a in config["agents"] for i in range(config["episodes_per_policy"])}
    if len(rows) != len(expected) or {(r["controller"],r["seeds"]["environment"]) for r in rows} != expected:
        raise ValueError("Require the complete fixed calibration grid")
    rng = np.random.default_rng(config["bootstrap_seed"])
    indices = rng.integers(0,config["episodes_per_policy"],(config["bootstrap_repetitions"],config["episodes_per_policy"]))
    agents = {}
    for agent in config["agents"]:
        selected = sorted([r for r in rows if r["controller"] == agent], key=lambda r:r["seeds"]["environment"])
        scores = np.array([r["return_"] for r in selected])
        lo,hi = np.quantile(scores[indices].mean(axis=1),[.025,.975])
        diagnostics = {key:sum(r["diagnostics"][key] for r in selected) for key in
            ("oxygen_pixel_checks","oxygen_pixel_matches","low_oxygen_decisions","normal_oxygen_decisions","unclassified_decisions")}
        agents[agent] = dict(mean_return=float(scores.mean()),ci_low=float(lo),ci_high=float(hi),
            **screening(selected,config), decisions=sum(r["decisions"] for r in selected),
            episode_seconds=sum(r["elapsed_seconds"] for r in selected),
            frame_limit_episodes=sum(r["frames"]>=config["max_frames"] for r in selected),
            no_positive_reward_episodes=sum(r["diagnostics"]["first_positive_reward_decision"] is None for r in selected),
            **diagnostics)
    ready = [a for a,v in agents.items() if v["usable"]]
    return dict(agents=agents, candidate_pairs=[list(p) for p in itertools.combinations(ready,2)],
        interpretation="Calibration and operational screening only; not a score-equivalence or switching-effect result",episodes=len(rows),
        interval_method="Pointwise 95% percentile bootstrap; common episode-seed blocks across agents")


def analyze(source: Path, output: Path) -> None:
    meta = json.loads((source / "run.json").read_text())
    if meta["status"] != "complete":
        raise ValueError("Calibration is incomplete")
    portable = (source / "bundle.json").exists()
    if portable:
        for name,digest in json.loads((source / "bundle.json").read_text())["files_sha256"].items():
            if file_hash(source/name) != digest:
                raise ValueError("Portable pilot changed")
    for name,digest in meta["output_sha256"].items():
        if portable and name != "episodes.jsonl" and not (source/name).exists():
            continue
        if file_hash(source/name) != digest:
            raise ValueError("Pilot artifact changed: "+name)
    rows = [json.loads(line) for line in (source / "episodes.jsonl").read_text().splitlines()]
    report = statistics(rows,meta["configuration"])
    output.mkdir(parents=True,exist_ok=True)
    for name in ("run.json","episodes.jsonl"):
        if (source/name).resolve() != (output/name).resolve():
            (output/name).write_bytes((source/name).read_bytes())
    write_json(output / "statistics.json",report)
    write_json(output / "bundle.json",dict(files_sha256={n:file_hash(output/n) for n in ("run.json","episodes.jsonl","statistics.json")},
        excluded="Large per-decision traces remain local; portable reproduction verifies statistics, not emulator dynamics"))
    print(json.dumps(report),flush=True)


def execute(plan_path: Path, output: Path) -> None:
    plan = load_plan(plan_path)
    config = plan["configuration"]
    output.mkdir(parents=True,exist_ok=False)
    started = time.monotonic()
    entries = load_checkpoints(Path(config["manifest"]))
    metadata: Dict[str, Any] = dict(status="running", started_utc=utc(), configuration=config,
        plan_sha256=file_hash(plan_path), project=revision(), dependencies=dependency_report(),
        checkpoint_hashes={a:entries[a].verify() for a in config["agents"]})
    write_json(output / "run.json",metadata)
    try:
        validation = controls(config,output / "controls",started+config["max_seconds"])
        metadata.update(validation=validation,environment=validation["environment"])
        jobs = [(a,b,min(b+config["shard_size"],config["episodes_per_policy"])) for a in config["agents"]
                for b in range(0,config["episodes_per_policy"],config["shard_size"])]
        shards = []
        with ProcessPoolExecutor(max_workers=config["workers"],mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(calibration_shard,config,a,b,e,str(output / "shards" / f"{a}-{b:04}"),
                                   started+config["max_seconds"]) for a,b,e in jobs]
            for future in as_completed(futures):
                shards.append(future.result())
        shards.sort(key=lambda r:(r["metadata"]["agent"],r["metadata"]["begin"]))
        with (output / "episodes.jsonl").open("x") as stream:
            for shard in shards:
                for row in shard["metadata"]["episodes"]:
                    stream.write(json.dumps(dict(row,shard=str(Path(shard["directory"]).relative_to(output))),sort_keys=True)+"\n")
        metadata.update(status="complete",completed_utc=utc(),elapsed_seconds=time.monotonic()-started,
            output_sha256={str(p.relative_to(output)):file_hash(p) for p in output.rglob("*") if p.is_file() and p != output / "run.json"})
    except BaseException as error:
        metadata.update(status="failed",error=str(error),elapsed_seconds=time.monotonic()-started)
        raise
    finally:
        write_json(output / "run.json",metadata)
    analyze(output,Path("data/seaquest-pilot"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    frozen = sub.add_parser("freeze")
    frozen.add_argument("--config",type=Path,required=True)
    frozen.add_argument("--output",type=Path,required=True)
    run = sub.add_parser("execute")
    run.add_argument("--plan",type=Path,required=True)
    run.add_argument("--output",type=Path,required=True)
    summary = sub.add_parser("analyze")
    summary.add_argument("--source",type=Path,required=True)
    summary.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.config,args.output)
    elif args.command == "execute":
        execute(args.plan,args.output)
    else:
        analyze(args.source,args.output)


if __name__ == "__main__":
    main()
