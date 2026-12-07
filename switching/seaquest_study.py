"""Frozen full-game and shared-source continuation experiments for Seaquest."""

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import itertools
import json
import multiprocessing
from pathlib import Path
import pickle
import time
from typing import Any, Dict, List, Tuple

from .cli import revision, write_json
from .config import Condition, EpisodeSeed, Experiment, load_checkpoints
from .equivalence_study import utc
from .launch_study import native_bytes
from .policies import dependency_report
from .recovery_study import load_plan
from .runner import EvaluationRunner, JsonlSink, observation_hash
from .schedules import Schedule
from .seaquest_oxygen import PIXEL_RULE, pixel_check
from .seaquest_pilot import SeaquestEnvironment, features, runtime as pilot_runtime
from .snapshots import Snapshot, capture_randomness, restore_randomness, seed_external
from .study import file_hash


class StudyEnvironment(SeaquestEnvironment):
    """Correct only the read-only pixel diagnostic; leave emulator dynamics intact."""

    def step(self, action: int) -> Any:
        result = super().step(action)
        after = self.last_features["after"]
        if "oxygen_pixel_match" in after:
            original = after["oxygen_pixel_match"]
            check = pixel_check(self.rgb(), after["oxygen_raw"])
            after.update(oxygen_white_only_match=original, oxygen_pixel_match=check["matches"],
                         oxygen_pixel_validation=check)
            self.diagnostics["oxygen_pixel_matches"] += int(check["matches"])-int(original)
        return result


class StudySink:
    def __init__(self, downstream: Any, binding: Dict[str, Any], digest: bool = False) -> None:
        self.downstream, self.binding, self.record_digest = downstream, binding, digest
        self.episodes: List[Dict[str, Any]] = []
        self.reset_digest()

    def reset_digest(self) -> None:
        self.digest = hashlib.sha256()
        self.actions: List[int] = []

    def emit(self, row: Dict[str, Any]) -> None:
        record = dict(row)
        if row["type"] == "step":
            record["seaquest"] = copy.deepcopy(self.binding["env"].last_features)
            if self.record_digest:
                keys = ("decision","action","reward","lives","frames","done","observation_sha256","seaquest")
                self.digest.update(json.dumps({k:record[k] for k in keys},sort_keys=True).encode())
                self.actions.append(record["action"])
        elif row["type"] == "episode":
            record["diagnostics"] = copy.deepcopy(self.binding["env"].diagnostics)
            if self.record_digest:
                record["trace_sha256"] = self.digest.hexdigest()
            self.episodes.append(record)
        self.downstream.emit(record)


def pairs(config: Dict[str, Any]) -> List[Tuple[str, str]]:
    return list(itertools.combinations(config["agents"],2))


def full_jobs(config: Dict[str, Any], begin: int = 0, end: Any = None) -> List[Dict[str, Any]]:
    end = config["full_game_seed_blocks"] if end is None else end
    jobs = []
    for i in range(begin,end):
        seed = config["full_game_seed_start"]+i
        for agent in config["agents"]:
            jobs.append(dict(name="solo-"+agent,kind="solo",agents=[agent],interval=1000,reverse=False,seed=seed))
        for p,pair in enumerate(pairs(config)):
            for k,interval in enumerate(config["intervals"]):
                jobs.append(dict(name=f"periodic-{pair[0]}-{pair[1]}-K{interval}",kind="periodic",
                    agents=list(pair),interval=interval,reverse=bool((i+p+k)%2),seed=seed))
    return jobs


def experiment(config: Dict[str, Any], seed: int, conditions: Tuple[Condition, ...]) -> Experiment:
    return Experiment("Seaquest","final",(EpisodeSeed(seed,seed+1000000,seed+2000000),),conditions,
        epsilon=config["epsilon"],tau=config["tau"],horizon=config["horizon"],event_window=config["event_window"])


def runtime(config: Dict[str, Any]) -> Tuple[Any, Dict[str, Any], Dict[str, Any]]:
    adapted = dict(config,control_seed_start=min(config["control_seed_bases"].values()))
    return pilot_runtime(adapted,config["agents"])


def rng_hash() -> str:
    state = capture_randomness()
    normalized: Dict[str, Any] = {"python":state["python"]}
    if "numpy" in state:
        a = state["numpy"]
        normalized["numpy"] = (a[0],a[1].tobytes(),a[2],a[3],a[4])
    if "torch" in state:
        normalized["torch"] = state["torch"].numpy().tobytes()
    return hashlib.sha256(pickle.dumps(normalized,protocol=4)).hexdigest()


def checked_restore(snapshot: Snapshot, env: Any, identity: Dict[str, Any]) -> Any:
    obs = snapshot.restore(env)
    if (observation_hash(obs) != identity["observation_sha256"] or env.status() != identity["status"]
            or hashlib.sha256(native_bytes(env)).hexdigest() != identity["native_sha256"]
            or rng_hash() != identity["external_rng_sha256"]):
        raise ValueError("Restored evaluation state differs from indexed source state")
    return obs


def prefix(env: Any, policy: Any, config: Dict[str, Any], context: Dict[str, Any], sink: Any,
           deadline: float) -> Tuple[Any, bool, float]:
    obs = env.reset()
    seed_external(context["seeds"]["exploration"])
    total,done = 0.0,False
    for d in range(config["tau"]):
        if time.monotonic() > deadline:
            raise RuntimeError("Study runtime cap exhausted")
        action = policy.act(obs,config["epsilon"])
        obs,reward,done,info = env.step(action)
        if reward != info.get("true_reward",reward):
            raise ValueError("Source rewards were clipped")
        total += reward
        sink.emit(dict(context,type="step",phase="prefix",controller=context["source"],decision=d,
            action=action,reward=float(reward),done=done,observation_sha256=observation_hash(obs),**env.status()))
        if done:
            break
    return obs,not done,total


def state_identity(env: Any, obs: Any) -> Dict[str, Any]:
    return dict(observation_sha256=observation_hash(obs),status=env.status(),
        native_sha256=hashlib.sha256(native_bytes(env)).hexdigest(),external_rng_sha256=rng_hash())


def continuation(runner: Any, env: Any, obs: Any, config: Dict[str, Any], context: Dict[str, Any],
                 receiver: str, sink: StudySink) -> Dict[str, Any]:
    sink.reset_digest()
    start = dict(context,branch=receiver)
    sink.emit(dict(start,type="branch_start",controller=receiver,**state_identity(env,obs),decisions=env.decisions))
    exp = experiment(config,env.seed,(Condition("reference","solo",(receiver,)),))
    runner._rollout(env,obs,exp,start,controller=receiver,start=config["tau"],horizon=config["horizon"],
                    phase="continuation",previous_controller=context["source"] if receiver != context["source"] else None)
    result = sink.episodes[-1]
    sink.emit(dict(context,type="branch_end",branch=receiver,return_=result["return_"],decisions=result["decisions"],
        trace_sha256=result["trace_sha256"],status=env.status()))
    return result


def validate_controls(config: Dict[str, Any], output: Path, deadline: float) -> Dict[str, Any]:
    import torch
    output.mkdir(parents=True,exist_ok=False)
    original,models,environment = runtime(config)
    raw = JsonlSink(output/"records.jsonl",max_bytes=config["max_bytes_per_shard"])
    binding: Dict[str, Any] = {}
    sink = StudySink(raw,binding,True)
    def factory(seed: int) -> StudyEnvironment:
        env = StudyEnvironment(original,seed,config["pixel_stride"])
        binding["env"] = env
        return env
    results = []
    full_copies = []
    try:
        for source in config["agents"]:
            models[source+"-copy"] = models[source].identical_copy()
            runner = EvaluationRunner(factory,models,sink,deadline=deadline)
            validated_full = False
            source_eligible = 0
            for index in range(config["control_attempts_per_source"]):
                seed = config["control_seed_bases"][source]+index
                env = factory(seed)
                ctx = dict(episode_id=f"control-{source}-{seed}",source=source,game="Seaquest",split="pilot",
                           epsilon=config["epsilon"],seeds=asdict(EpisodeSeed(seed,seed+1000000,seed+2000000)))
                try:
                    obs,eligible,_ = prefix(env,models[source],config,ctx,sink,deadline)
                    if not eligible:
                        results.append(dict(source=source,seed=seed,eligible=False))
                        continue
                    source_eligible += 1
                    identity = state_identity(env,obs)
                    snapshot = Snapshot.capture(env,obs,config["tau"])
                    path = output/(f"{source}-{seed}.pt")
                    torch.save(snapshot,path,pickle_protocol=4)
                    restore_randomness(snapshot.randomness)
                    reference = continuation(runner,env,obs,config,ctx,source,sink)
                    restored = checked_restore(snapshot,env,identity)
                    copied = continuation(runner,env,restored,config,ctx,source+"-copy",sink)
                    durable = torch.load(path,map_location="cpu")
                    restored = checked_restore(durable,env,identity)
                    loaded = continuation(runner,env,restored,config,ctx,source,sink)
                    if len({r["trace_sha256"] for r in (reference,copied,loaded)}) != 1:
                        raise ValueError("Restored copy/durable Seaquest trajectory differs from untouched reference")
                    results.append(dict(source=source,seed=seed,eligible=True,passed=True,
                        continuation_decisions=reference["decisions"],trace_sha256=reference["trace_sha256"],
                        snapshot_file=path.name,snapshot_sha256=file_hash(path)))
                finally:
                    env.close()
                if not validated_full:
                    reference_hash = None
                    for interval,reverse in [(0,False)]+[(k,r) for k in config["intervals"] for r in (False,True)]:
                        env = factory(seed)
                        try:
                            obs = env.reset()
                            seed_external(seed+1000000)
                            cond = Condition(f"copy-{source}-K{interval}-{int(reverse)}","periodic" if interval else "solo",
                                (source,source+"-copy") if interval else (source,),interval=interval or 1000)
                            exp = experiment(config,seed,(cond,))
                            context = dict(ctx,condition=cond.name,schedule_kind=cond.kind,
                                controllers=list(reversed(cond.agents)) if reverse else list(cond.agents),
                                reversed=reverse,interval=cond.interval)
                            sink.reset_digest()
                            runner._rollout(env,obs,exp,context,schedule=Schedule(cond,seed+2000000,reverse),
                                            horizon=1100,phase="control-full")
                            if interval == 0:
                                reference_hash = sink.digest.hexdigest()
                            elif sink.digest.hexdigest() != reference_hash or len(sink.actions) <= interval:
                                raise ValueError("Full-game copy schedule mismatch or no handoff exposure")
                            else:
                                full_copies.append(dict(source=source,interval=interval,reverse=reverse,passed=True,decisions=len(sink.actions)))
                        finally:
                            env.close()
                    validated_full = True
            if not source_eligible:
                raise ValueError("No eligible midgame control for source "+source)
            print(json.dumps(dict(phase="controls",source=source,eligible=source_eligible,full_copy_comparisons=8)),flush=True)
    finally:
        raw.close()
    report = dict(passed=True,paired_controls=results,full_copy_controls=full_copies,environment=environment,
        records_sha256=file_hash(output/"records.jsonl"),snapshot_method="seed-action-replay-v1")
    write_json(output/"validation.json",report)
    return report


def collect_task(config: Dict[str, Any], task: Dict[str, Any], output_name: str, deadline: float,
                 plan_hash: str) -> Dict[str, Any]:
    import torch
    output = Path(output_name)
    output.mkdir(parents=True,exist_ok=False)
    (output/"snapshots").mkdir()
    original,models,environment = runtime(config)
    binding: Dict[str, Any] = {}
    def factory(seed: int) -> StudyEnvironment:
        env = StudyEnvironment(original,seed,config["pixel_stride"])
        binding["env"] = env
        return env
    raw = JsonlSink(output/"records.jsonl",max_bytes=config["max_bytes_per_shard"],metadata={"study_plan_sha256":plan_hash})
    sink = StudySink(raw,binding,task["kind"] == "paired")
    runner = EvaluationRunner(factory,models,sink,deadline=deadline)
    started = time.monotonic()
    metadata: Dict[str, Any] = dict(status="running",task=task,environment=environment)
    write_json(output/"run.json",metadata)
    bank,paired = [],[]
    try:
        if task["kind"] == "full":
            jobs = full_jobs(config,task["begin"],task["end"])
            for index,job in enumerate(jobs):
                env = factory(job["seed"])
                try:
                    obs = env.reset()
                    seed_external(job["seed"]+1000000)
                    cond = Condition(job["name"],job["kind"],tuple(job["agents"]),job["interval"])
                    exp = experiment(config,job["seed"],(cond,))
                    agents = list(reversed(job["agents"])) if job["reverse"] else job["agents"]
                    context = dict(game="Seaquest",split="final",epsilon=config["epsilon"],condition=job["name"],
                        schedule_kind=job["kind"],interval=job["interval"],reversed=job["reverse"],controllers=agents,
                        seeds=asdict(exp.seeds[0]),episode_id=f"{job['name']}:{job['seed']}:{int(job['reverse'])}",
                        config_sha256=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest())
                    if job["kind"] == "solo":
                        context["controller"] = agents[0]
                    runner._rollout(env,obs,exp,context,schedule=Schedule(cond,job["seed"]+2000000,job["reverse"]))
                finally:
                    env.close()
                if (index+1)%15 == 0:
                    print(json.dumps(dict(phase="full",shard=task["name"],episodes=index+1,elapsed_seconds=round(time.monotonic()-started,1))),flush=True)
        else:
            source = task["source"]
            for index in range(task["begin"],task["end"]):
                seed = config["paired_seed_bases"][source]+index
                env = factory(seed)
                ctx = dict(episode_id=f"paired-{source}-{seed}",source_episode=f"Seaquest:{source}:{seed}",source=source,
                    game="Seaquest",split="final",epsilon=config["epsilon"],tau=config["tau"],horizon=config["horizon"],
                    seeds=asdict(EpisodeSeed(seed,seed+1000000,seed+2000000)))
                try:
                    obs,eligible,score = prefix(env,models[source],config,ctx,sink,deadline)
                    row = dict(ctx,eligible=eligible,source_decisions=env.decisions,prefix_return=score,status=env.status())
                    if eligible:
                        check = pixel_check(env.rgb(),int(env.wrapped.ale.getRAM()[102]))
                        state_features = features(env)
                        context_class = state_features["oxygen_context"] if check["matches"] else "unclassified"
                        identity = state_identity(env,obs)
                        snapshot = Snapshot.capture(env,obs,config["tau"])
                        path = output/"snapshots"/(ctx["episode_id"]+".pt")
                        torch.save(snapshot,path,pickle_protocol=4)
                        row.update(identity,features=state_features,oxygen_pixels=check,oxygen_context=context_class,
                            snapshot_file=str(path.relative_to(output)),snapshot_sha256=file_hash(path))
                        outcomes = {}
                        for receiver in config["agents"]:
                            restored = checked_restore(snapshot,env,identity)
                            branch = continuation(runner,env,restored,config,ctx,receiver,sink)
                            outcomes[receiver] = {k:branch[k] for k in ("return_","decisions","trace_sha256","frames","lives","done","diagnostics")}
                        paired.append(dict(row,outcomes=outcomes))
                    bank.append(row)
                    sink.emit(dict(row,type="eligibility"))
                finally:
                    env.close()
                if (index+1-task["begin"])%5 == 0:
                    print(json.dumps(dict(phase="paired",shard=task["name"],attempted=index+1-task["begin"],eligible=len(paired))),flush=True)
        for name,rows in (("episodes.jsonl",sink.episodes if task["kind"] == "full" else []),("bank.jsonl",bank),("paired.jsonl",paired)):
            with (output/name).open("x") as stream:
                for row in rows:
                    stream.write(json.dumps(row,sort_keys=True)+"\n")
        metadata.update(status="complete",elapsed_seconds=time.monotonic()-started,full_episodes=len(sink.episodes) if task["kind"] == "full" else 0,
            source_attempts=len(bank),eligible=len(paired))
    except BaseException as error:
        metadata.update(status="failed",error=str(error))
        raise
    finally:
        raw.close()
        metadata["output_sha256"] = {p.name:file_hash(p) for p in output.iterdir() if p.is_file() and p.name != "run.json"}
        write_json(output/"run.json",metadata)
    return dict(directory=str(output),metadata=metadata)


def tasks(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    full = [dict(kind="full",name=f"full-{i:04}",begin=i,end=min(i+config["full_shard_seed_blocks"],config["full_game_seed_blocks"]))
            for i in range(0,config["full_game_seed_blocks"],config["full_shard_seed_blocks"])]
    paired = [dict(kind="paired",source=a,name=f"paired-{a}-{i:04}",begin=i,
        end=min(i+config["paired_shard_attempts"],config["paired_attempts_per_source"])) for a in config["agents"]
        for i in range(0,config["paired_attempts_per_source"],config["paired_shard_attempts"])]
    return [job for combo in itertools.zip_longest(full,paired) for job in combo if job is not None]


def freeze(config_path: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    config = json.loads(config_path.read_text())
    expected = dict(game="Seaquest",agents=["seed0","seed1","seed2"],epsilon=.001,max_frames=108000,
        full_game_seed_start=160000,full_game_seed_blocks=100,intervals=[1,10,100,1000],paired_attempts_per_source=100,
        paired_seed_bases={"seed0":165000,"seed1":166000,"seed2":167000},tau=1000,horizon=1000,
        control_seed_bases={"seed0":158000,"seed1":158100,"seed2":158200},control_attempts_per_source=2,
        workers=2,bootstrap_repetitions=100000,bootstrap_seed=2026,full_game_primary_family=36,paired_primary_family=6)
    if any(config[k] != v for k,v in expected.items()):
        raise ValueError("Configuration differs from declared final design")
    pilot = json.loads(Path("data/seaquest-pilot/statistics.json").read_text())
    if any(not pilot["agents"][a]["usable"] for a in config["agents"]):
        raise ValueError("A candidate failed pilot screening")
    oxygen = json.loads(Path("data/seaquest-oxygen-validation-v2/validation.json").read_text())
    if oxygen["pixel_matches"] != oxygen["pixel_checks"] or oxygen["implementation_sha256"] != file_hash(Path("switching/seaquest_oxygen.py")):
        raise ValueError("Corrected oxygen validation is missing or changed")
    files = list(Path("switching").glob("*.py")) + [config_path,Path(config["manifest"]),Path("docs/seaquest-switching-protocol.md"),
        Path("tests/test_seaquest_study.py"),Path("data/seaquest-pilot/statistics.json"),Path("data/seaquest-pilot/trace-audit.json"),
        Path("data/seaquest-oxygen-validation-v2/validation.json"),Path("docs/seaquest-environment-probe.json")]
    write_json(output,dict(created_utc=utc(),configuration=config,project=revision(),
        files_sha256={str(p):file_hash(p) for p in sorted(files)},registration="Local freeze before controls or different-policy final outcomes"))


def execute(plan_path: Path, output: Path) -> None:
    plan = load_plan(plan_path)
    config = plan["configuration"]
    output.mkdir(parents=True,exist_ok=False)
    started = time.monotonic()
    entries = load_checkpoints(Path(config["manifest"]))
    metadata: Dict[str, Any] = dict(status="running",phase="controls",started_utc=utc(),configuration=config,
        plan_sha256=file_hash(plan_path),project=revision(),dependencies=dependency_report(),oxygen_rule=PIXEL_RULE,
        checkpoint_hashes={a:entries[a].verify() for a in config["agents"]})
    write_json(output/"run.json",metadata)
    try:
        validation = validate_controls(config,output/"controls",started+config["max_seconds"])
        jobs = tasks(config)
        metadata.update(phase="collection",validation=validation,environment=validation["environment"],total_tasks=len(jobs),completed_tasks=0)
        write_json(output/"run.json",metadata)
        completed = []
        with ProcessPoolExecutor(max_workers=config["workers"],mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(collect_task,config,task,str(output/"shards"/task["name"]),started+config["max_seconds"],metadata["plan_sha256"]) for task in jobs]
            for future in as_completed(futures):
                completed.append(future.result())
                metadata.update(completed_tasks=len(completed),full_episodes_completed=sum(r["metadata"]["full_episodes"] for r in completed),
                    source_attempts_completed=sum(r["metadata"]["source_attempts"] for r in completed))
                write_json(output/"run.json",metadata)
        completed.sort(key=lambda r:r["metadata"]["task"]["name"])
        for filename in ("episodes.jsonl","bank.jsonl","paired.jsonl"):
            with (output/filename).open("x") as stream:
                for shard in completed:
                    directory = Path(shard["directory"])
                    for line in (directory/filename).read_text().splitlines():
                        row = json.loads(line)
                        if row.get("snapshot_file"):
                            row["snapshot_file"] = str(directory.relative_to(output)/row["snapshot_file"])
                        row["shard"] = str(directory.relative_to(output))
                        stream.write(json.dumps(row,sort_keys=True)+"\n")
        metadata.update(status="complete",phase="complete",completed_utc=utc(),elapsed_seconds=time.monotonic()-started,
            output_sha256={str(p.relative_to(output)):file_hash(p) for p in output.rglob("*") if p.is_file() and p.suffix != ".pt" and p != output/"run.json"})
    except BaseException as error:
        metadata.update(status="failed",error=str(error),elapsed_seconds=time.monotonic()-started)
        raise
    finally:
        write_json(output/"run.json",metadata)
    from .seaquest_study_analysis import analyze
    analyze(output,Path("data/seaquest-switching-final"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    frozen = sub.add_parser("freeze")
    frozen.add_argument("--config",type=Path,required=True)
    frozen.add_argument("--output",type=Path,required=True)
    run = sub.add_parser("execute")
    run.add_argument("--plan",type=Path,required=True)
    run.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.config,args.output)
    else:
        execute(args.plan,args.output)


if __name__ == "__main__":
    main()
