"""Resource-bounded third-game calibration and periodic-switching pilot."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import itertools
import json
import multiprocessing
from pathlib import Path
import statistics as stdstats
import time
from typing import Any, Dict, List, Tuple

from .cli import revision, write_json
from .config import Condition, EpisodeSeed, Experiment, load_checkpoints
from .equivalence_study import utc
from .policies import ALEEnvironment, TorchPolicy, dependency_report, load_upstream
from .recovery_study import load_plan
from .runner import EvaluationRunner, JsonlSink, observation_hash
from .schedules import Schedule
from .snapshots import seed_external
from .study import file_hash


DIRECTIONS = ((0,0),(0,0),(0,-1),(1,0),(-1,0),(0,1),(1,-1),(-1,-1),(1,1),(-1,1),
              (0,-1),(1,0),(-1,0),(0,1),(1,-1),(-1,-1),(1,1),(-1,1))
PHYSICS = ("decision","action","reward","lives","frames","done","observation_sha256")


def direction(index: int, mapping: Dict[str, int]) -> Tuple[int, int]:
    return DIRECTIONS[mapping[str(index)]]


class PilotSink:
    def __init__(self, downstream: Any) -> None:
        self.downstream = downstream
        self.episodes: List[Dict[str, Any]] = []
        self.reset_digest()

    def reset_digest(self) -> None:
        self.digest = hashlib.sha256()
        self.actions: List[int] = []

    def emit(self, row: Dict[str, Any]) -> None:
        record = dict(row)
        if row["type"] == "step":
            self.digest.update(json.dumps({k:row[k] for k in PHYSICS},sort_keys=True).encode())
            self.actions.append(row["action"])
        elif row["type"] == "episode":
            record["trace_sha256"] = self.digest.hexdigest()
            self.episodes.append(record)
        self.downstream.emit(record)


def runtime(config: Dict[str, Any]) -> Tuple[Any, Dict[str, Any], Dict[str, Any]]:
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not dependency_report()["compatible"]:
        raise ValueError("Use the original-dependency Linux environment")
    original = load_upstream(Path("third_party/atari-agents"))
    entries = load_checkpoints(Path(config["manifest"]))
    env = ALEEnvironment(original,"MsPacman",config["control_seed_start"],config["max_frames"])
    try:
        obs = env.reset()
        environment = env.metadata()
        if environment != json.loads(Path("docs/mspacman-environment-probe.json").read_text()):
            raise ValueError("MsPacman environment differs from its probe")
        policies = {}
        for a in config["candidate_agents"]:
            c = entries[a]
            if (c.game,c.training_seed,c.step,c.algorithm,c.protocol)!=("MsPacman",int(a[-1]),50000000,"DQN","modern"):
                raise ValueError("Require one declared final modern-DQN checkpoint per training seed")
            policies[a] = TorchPolicy(original,c,9)
            with torch.inference_mode():
                q = policies[a].model(obs)
                if tuple(q.shape)!=(1,9) or not torch.isfinite(q).all() or policies[a].model.training:
                    raise ValueError("Invalid MsPacman inference")
    finally:
        env.close()
    return original,policies,environment


def jobs(config: Dict[str, Any], begin: int = 0, end: Any = None) -> List[Dict[str, Any]]:
    result = []
    for i in range(begin,config["episodes_per_agent"] if end is None else end):
        seed = config["episode_seed_start"]+i
        for a in config["agents"]:
            result.append(dict(name="solo-"+a,kind="solo",agents=[a],seed=seed,interval=1,reverse=False))
        if config["stage"] == "switching":
            for p,pair in enumerate(itertools.combinations(config["agents"],2)):
                for k in config["intervals"]:
                    result.append(dict(name=f"periodic-{pair[0]}-{pair[1]}-K{k}",kind="periodic",agents=list(pair),
                        seed=seed,interval=k,reverse=bool((i+p)%2)))
    return result


def experiment(config: Dict[str, Any], seed: int, condition: Condition, sampling: bool = True) -> Experiment:
    return Experiment("MsPacman","calibration" if config["stage"]=="calibration" else "final",
        (EpisodeSeed(seed,seed+1000000,seed+2000000),),(condition,),epsilon=config["epsilon"],
        max_frames=config["max_frames"],event_window=config["event_window"],
        observation_stride=config["observation_stride"] if sampling else 0)


def rollout(config: Dict[str, Any], job: Dict[str, Any], original: Any, policies: Dict[str, Any],
            sink: PilotSink, deadline: float, plan_hash: str, horizon: Any = None, sampling: bool = True) -> Dict[str, Any]:
    env = ALEEnvironment(original,"MsPacman",job["seed"],config["max_frames"])
    try:
        obs = env.reset()
        seed_external(job["seed"]+1000000)
        cond = Condition(job["name"],job["kind"],tuple(job["agents"]),job["interval"])
        exp = experiment(config,job["seed"],cond,sampling)
        order = list(reversed(job["agents"])) if job["reverse"] else job["agents"]
        context = dict(episode_id=f"{job['name']}:{job['seed']}:{int(job['reverse'])}",game="MsPacman",split=exp.split,
            condition=job["name"],controllers=order,schedule_kind=job["kind"],interval=job["interval"],
            reversed=job["reverse"],epsilon=config["epsilon"],seeds=asdict(exp.seeds[0]),study_plan_sha256=plan_hash,
            initial_observation_sha256=observation_hash(obs),initial_status=env.status())
        if job["kind"]=="solo":
            context["controller"] = order[0]
        sink.reset_digest()
        runner = EvaluationRunner(lambda s:ALEEnvironment(original,"MsPacman",s,config["max_frames"]),policies,sink,deadline=deadline)
        runner._rollout(env,obs,exp,context,schedule=Schedule(cond,job["seed"]+2000000,job["reverse"]),horizon=horizon)
        return sink.episodes[-1]
    finally:
        env.close()


def controls(config: Dict[str, Any], output: Path, deadline: float, plan_hash: str) -> Dict[str, Any]:
    output.mkdir(parents=True,exist_ok=False)
    original,policies,environment = runtime(config)
    raw = JsonlSink(output/"records.jsonl",max_bytes=config["max_bytes_per_shard"])
    sink = PilotSink(raw)
    results = []
    try:
        for index,agent in enumerate(config["candidate_agents"]):
            policies[agent+"-copy"] = policies[agent].identical_copy()
            passed = False
            for attempt in range(config["control_attempts_per_agent"]):
                seed = config["control_seed_start"]+10*index+attempt
                job = dict(name=f"control-{agent}-baseline",kind="solo",agents=[agent],seed=seed,interval=1,reverse=False)
                baseline = rollout(config,job,original,policies,sink,deadline,plan_hash,config["control_horizon"],False)
                actions = list(sink.actions)
                if len(actions)<=200:
                    results.append(dict(agent=agent,seed=seed,eligible=False,decisions=len(actions)))
                    continue
                copies = []
                for k in config["intervals"]:
                    for reverse in (False,True):
                        j = dict(job,name=f"control-{agent}-K{k}-reverse{int(reverse)}",kind="periodic",agents=[agent,agent+"-copy"],interval=k,reverse=reverse)
                        copied = rollout(config,j,original,policies,sink,deadline,plan_hash,config["control_horizon"],False)
                        if copied["trace_sha256"]!=baseline["trace_sha256"] or copied["handoffs"]<2:
                            raise ValueError("Identical-copy mismatch or insufficient handoff exposure")
                        copies.append(dict(interval=k,reverse=reverse,passed=True,handoffs=copied["handoffs"]))
                checker = EvaluationRunner(lambda s:ALEEnvironment(original,"MsPacman",s,config["max_frames"]),policies,sink)
                replay = checker.verify_replay(seed,seed+1000000,actions[:64],actions[64:])
                results.append(dict(agent=agent,seed=seed,eligible=True,passed=True,copies=copies,replay=replay,
                    trace_sha256=baseline["trace_sha256"],decisions=len(actions)))
                passed = True
                break
            if not passed:
                raise ValueError("No control with two K100 handoffs for "+agent)
            print(json.dumps(dict(phase="controls",agent=agent,passed=True)),flush=True)
    finally:
        raw.close()
    report = dict(passed=True,agents=results,environment=environment,records_sha256=file_hash(output/"records.jsonl"))
    write_json(output/"validation.json",report)
    return report


def collect(config: Dict[str, Any], begin: int, end: int, output_name: str, deadline: float, plan_hash: str) -> Dict[str, Any]:
    output = Path(output_name)
    output.mkdir(parents=True,exist_ok=False)
    original,policies,environment = runtime(config)
    raw = JsonlSink(output/"records.jsonl",max_bytes=config["max_bytes_per_shard"])
    sink = PilotSink(raw)
    started = time.monotonic()
    meta: Dict[str, Any] = dict(status="running",begin=begin,end=end,environment=environment)
    write_json(output/"run.json",meta)
    try:
        for j in jobs(config,begin,end):
            rollout(config,j,original,policies,sink,deadline,plan_hash)
            print(json.dumps(dict(phase=config["stage"],shard=output.name,episodes=len(sink.episodes))),flush=True)
        (output/"episodes.jsonl").write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in sink.episodes))
        meta.update(status="complete",episodes=len(sink.episodes),elapsed_seconds=time.monotonic()-started)
    except BaseException as error:
        meta.update(status="failed",error=str(error))
        raise
    finally:
        raw.close()
        meta["output_sha256"] = {p.name:file_hash(p) for p in output.iterdir() if p.is_file() and p.name!="run.json"}
        write_json(output/"run.json",meta)
    return dict(directory=str(output),metadata=meta)


def estimate(values: Any, indices: Any, alpha: float = .05) -> Dict[str, Any]:
    import numpy as np
    low,high = np.quantile(values[indices].mean(axis=1),[alpha/2,1-alpha/2])
    return dict(mean=float(values.mean()),ci_low=float(low),ci_high=float(high),episodes=len(values),constant=bool((values==values[0]).all()))


def statistics(rows: List[Dict[str, Any]], config: Dict[str, Any]) -> Dict[str, Any]:
    import numpy as np
    expected = {(j["name"],j["seed"]):j for j in jobs(config)}
    observed = {}
    for row in rows:
        key = (row["condition"],row["seeds"]["environment"])
        if key not in expected or key in observed or not row["done"] or row["game"]!="MsPacman" or row["epsilon"]!=config["epsilon"] or not np.isfinite(row["return_"]):
            raise ValueError("Unexpected, duplicated or incomplete episode")
        job = expected[key]
        order = list(reversed(job["agents"])) if job["reverse"] else job["agents"]
        if (row["controllers"]!=order or row["reversed"]!=job["reverse"] or row["interval"]!=job["interval"]
                or row["seeds"]!={"environment":job["seed"],"exploration":job["seed"]+1000000,"schedule":job["seed"]+2000000}):
            raise ValueError("Controller assignment differs from fixed plan")
        observed[key] = row
    if set(observed)!=set(expected):
        raise ValueError("Incomplete fixed episode grid")
    n = config["episodes_per_agent"]
    indices = np.random.default_rng(config["bootstrap_seed"]).integers(0,n,(config["bootstrap_repetitions"],n))
    seeds = range(config["episode_seed_start"],config["episode_seed_start"]+n)
    summaries = {}
    values = {}
    for name in sorted({j["name"] for j in jobs(config)}):
        selected = [observed[name,s] for s in seeds]
        x = np.asarray([r["return_"] for r in selected],dtype=float)
        values[name] = x
        decisions = sum(r["decisions"] for r in selected)
        summary = dict(estimate(x,indices),mean_decisions=decisions/n,reward_per_1000_decisions=1000*float(x.sum())/decisions,
            handoff_episodes=sum(r["handoffs"]>0 for r in selected),frame_cap_episodes=sum(r["frames"]>=config["max_frames"] for r in selected),
            starts={a:sum(r["controllers"][0]==a for r in selected) for a in config["agents"]})
        if config["stage"]=="calibration":
            median = stdstats.median(x.tolist())
            positive = int((x>0).sum())
            reach = sum(r["decisions"]>=250 for r in selected)
            summary.update(median=median,positive=positive,reach250=reach,
                usable=median>=config["screen_min_median_return"] and positive>=config["screen_min_positive"] and reach>=config["screen_min_reach_250"])
        summaries[name] = summary
    contrasts = []
    solo_contrasts = []
    pairs = list(itertools.combinations(config["agents"],2)) if config["stage"]=="switching" else []
    for a,b in pairs:
        one,hundred = (values[f"periodic-{a}-{b}-K{k}"] for k in (1,100))
        contrasts.append(dict(pair=[a,b],k1_minus_k100=estimate(one-hundred,indices,.05/len(pairs))))
        for k in config["intervals"]:
            for baseline in (a,b):
                solo_contrasts.append(dict(pair=[a,b],interval=k,baseline=baseline,
                    pointwise=estimate(values[f"periodic-{a}-{b}-K{k}"]-values["solo-"+baseline],indices)))
    return dict(stage=config["stage"],episodes=len(rows),conditions=summaries,direct_comparisons=contrasts,
        secondary_solo_comparisons=solo_contrasts,
        ready_agents=[a for a in config["agents"] if summaries["solo-"+a].get("usable",False)] if config["stage"]=="calibration" else config["agents"],
        interpretation="Prospective focused pilot; direct family across selected pairs; solo contrasts and diagnostics pointwise/descriptive; no skill-equivalence claim")


def analyze(source: Path, output: Path) -> None:
    meta = json.loads((source/"run.json").read_text())
    if meta["status"]!="complete":
        raise ValueError("Require complete stage")
    portable = (source/"bundle.json").exists()
    if portable:
        for name,h in json.loads((source/"bundle.json").read_text())["files_sha256"].items():
            if file_hash(source/name)!=h:
                raise ValueError("Portable input changed")
    for name,h in meta["output_sha256"].items():
        if portable and name!="episodes.jsonl" and not (source/name).exists():
            continue
        if file_hash(source/name)!=h:
            raise ValueError("Raw stage artifact changed: "+name)
    rows = [json.loads(l) for l in (source/"episodes.jsonl").read_text().splitlines()]
    result = statistics(rows,meta["configuration"])
    output.mkdir(parents=True,exist_ok=True)
    for name in ("run.json","episodes.jsonl"):
        if (source/name).resolve()!=(output/name).resolve():
            (output/name).write_bytes((source/name).read_bytes())
    write_json(output/"statistics.json",result)
    write_json(output/"bundle.json",dict(files_sha256={n:file_hash(output/n) for n in ("run.json","episodes.jsonl","statistics.json")},
        excluded="Raw per-decision traces remain local; this reproduces numerical results, not emulator validation"))
    print(json.dumps(dict(stage=result["stage"],episodes=len(rows),ready_agents=result["ready_agents"],direct_comparisons=result["direct_comparisons"])),flush=True)


def freeze(config_path: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    c = json.loads(config_path.read_text())
    expected = dict(game="MsPacman",candidate_agents=["seed0","seed1","seed2"],intervals=[1,100],epsilon=.001,
        max_frames=108000,workers=2,bootstrap_repetitions=100000,observation_stride=37,event_window=10,
        control_horizon=301,control_attempts_per_agent=3,shard_seed_blocks=5)
    if any(c[k]!=v for k,v in expected.items()):
        raise ValueError("Configuration differs from focused pilot protocol")
    extras = []
    if c["stage"]=="calibration":
        if (c["agents"]!=c["candidate_agents"] or c["episodes_per_agent"]!=25 or c["episode_seed_start"]!=240000
                or c["control_seed_start"]!=239000 or c["bootstrap_seed"]!=20261206
                or (c["screen_min_median_return"],c["screen_min_positive"],c["screen_min_reach_250"])!=(1000,20,20)):
            raise ValueError("Incorrect calibration cohort")
    elif c["stage"]=="switching":
        path = Path(c["calibration_statistics"])
        ready = json.loads(path.read_text())["ready_agents"]
        if (len(ready)<2 or c["agents"]!=ready or c["episodes_per_agent"]!=20 or c["episode_seed_start"]!=241000
                or c["control_seed_start"]!=239100 or c["bootstrap_seed"]!=20261207):
            raise ValueError("Switching must use all and only passing agents on fresh fixed seeds")
        extras = [path,path.parent/"run.json"]
    else:
        raise ValueError("Unknown pilot stage")
    checkpoints = load_checkpoints(Path(c["manifest"]))
    if len({checkpoints[a].sha256 for a in c["candidate_agents"]})!=3 or len({checkpoints[a].training_seed for a in c["candidate_agents"]})!=3:
        raise ValueError("Require three distinct training runs")
    files = list(Path("switching").glob("*.py"))+extras+[config_path,Path(c["manifest"]),Path("docs/mspacman-pilot-protocol.md"),
        Path("docs/mspacman-environment-probe.json"),Path("tests/test_mspacman_pilot.py")]
    write_json(output,dict(created_utc=utc(),configuration=c,project=revision(),
        files_sha256={str(p):file_hash(p) for p in sorted(files)},registration="Local freeze before this stage's controls and outcomes"))


def execute(plan_path: Path, output: Path) -> None:
    plan = load_plan(plan_path)
    c = plan["configuration"]
    output.mkdir(parents=True,exist_ok=False)
    started = time.monotonic()
    meta: Dict[str, Any] = dict(status="running",phase="controls",configuration=c,started_utc=utc(),
        dependencies=dependency_report(),project=revision(),plan_sha256=file_hash(plan_path),
        checkpoint_hashes={a:load_checkpoints(Path(c["manifest"]))[a].verify() for a in c["candidate_agents"]})
    write_json(output/"run.json",meta)
    try:
        valid = controls(c,output/"controls",started+c["max_seconds"],meta["plan_sha256"])
        meta.update(validation=valid,environment=valid["environment"],phase="collection",completed_tasks=0,completed_episodes=0)
        write_json(output/"run.json",meta)
        ranges = [(i,min(i+c["shard_seed_blocks"],c["episodes_per_agent"])) for i in range(0,c["episodes_per_agent"],c["shard_seed_blocks"])]
        complete = []
        with ProcessPoolExecutor(max_workers=c["workers"],mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(collect,c,b,e,str(output/"shards"/f"blocks-{b:04}"),started+c["max_seconds"],meta["plan_sha256"]) for b,e in ranges]
            for future in as_completed(futures):
                complete.append(future.result())
                meta.update(completed_tasks=len(complete),completed_episodes=sum(s["metadata"]["episodes"] for s in complete))
                write_json(output/"run.json",meta)
        with (output/"episodes.jsonl").open("x") as stream:
            for shard in sorted(complete,key=lambda s:s["metadata"]["begin"]):
                directory = Path(shard["directory"])
                for line in (directory/"episodes.jsonl").read_text().splitlines():
                    stream.write(json.dumps(dict(json.loads(line),shard=str(directory.relative_to(output))),sort_keys=True)+"\n")
        meta.update(status="complete",phase="complete",completed_utc=utc(),elapsed_seconds=time.monotonic()-started,
            output_sha256={str(p.relative_to(output)):file_hash(p) for p in output.rglob("*") if p.is_file() and p!=output/"run.json"})
    except BaseException as error:
        meta.update(status="failed",error=str(error))
        raise
    finally:
        write_json(output/"run.json",meta)
    analyze(output,Path("data")/("mspacman-calibration" if c["stage"]=="calibration" else "mspacman-switching-pilot"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    for name in ("freeze","execute","analyze"):
        p = sub.add_parser(name)
        p.add_argument("--config" if name=="freeze" else "--plan" if name=="execute" else "--source",type=Path,required=True)
        p.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.command=="freeze":freeze(args.config,args.output)
    elif args.command=="execute":execute(args.plan,args.output)
    else:analyze(args.source,args.output)


if __name__=="__main__":
    main()
