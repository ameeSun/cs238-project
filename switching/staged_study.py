"""Gate a multi-policy study on independent checkpoints and fresh solo calibration."""

import argparse
import hashlib
import itertools
import json
import time
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

from . import analysis
from .cli import revision, runtime, write_json
from .config import Checkpoint, Condition, EpisodeSeed, Experiment, load_checkpoints
from .launch_study import ball_state
from .policies import ALEEnvironment, dependency_report
from .runner import EvaluationRunner, JsonlSink, observation_hash
from .serve_frequency import Binding, RULE, ServingEnvironment, ServingPolicy, ServingSink, audit_serves
from .serve_frequency_reproduction import equal_serialized
from .snapshots import seed_external
from .study import file_hash


def cohort_status(cohort: Dict[str, Any], entries: Mapping[str, Checkpoint]) -> Dict[str, Any]:
    policies = cohort["policies"]
    ids = [p["checkpoint"] for p in policies]
    runs = [p["training_run"] for p in policies]
    if (not ids or len(set(ids)) != len(ids) or len(set(runs)) != len(runs)
            or any(not isinstance(r, str) or not r for r in runs)):
        raise ValueError("Require unique checkpoints and explicit independent training-run identities")
    selected = [entries[name] for name in ids]
    if (any(e.copy_of for e in selected) or len({e.sha256 for e in selected}) != len(selected)
            or len({(e.game, e.algorithm, e.protocol, e.training_seed) for e in selected}) != len(selected)):
        raise ValueError("Copies or multiple checkpoints from one training run cannot expand the cohort")
    if any((e.game, e.algorithm, e.protocol) != ("Breakout", "DQN", "modern") for e in selected):
        raise ValueError("Primary cohort retains Breakout modern DQN; broader algorithms require a separate design")
    target = cohort["target_policies"]
    if type(target) is not int or target < len(ids):
        raise ValueError("Target count must include all declared candidate policies")
    return dict(policies=ids, available=len(ids), target=target, missing=target-len(ids),
                complete=len(ids)==target, protocol="modern", algorithm="DQN")


def phase2_design(ids: List[str], start: int = 85000, count: int = 100) -> Dict[str, Any]:
    if len(ids) < 2 or len(set(ids)) != len(ids) or count < 2 or count % 2:
        raise ValueError("Need distinct policies and an even number of episode seed blocks")
    jobs: List[Dict[str, Any]] = []
    pairs = list(itertools.combinations(sorted(ids), 2))
    for i in range(count):
        seeds = dict(environment=start+i, exploration=start+i+1000000, schedule=start+i+2000000)
        # One solo per agent/seed is reused for every incident pair and K.
        for agent in ids:
            jobs.append(dict(episode_id=f"solo:{agent}:{start+i}", kind="solo", agents=[agent], seeds=seeds))
        for pair_index, pair in enumerate(pairs):
            for interval_index, k in enumerate((1,10,100,1000)):
                reverse = bool((i + pair_index + interval_index) % 2)
                jobs.append(dict(episode_id=f"pair:{pair[0]}:{pair[1]}:K{k}:{start+i}", kind="periodic",
                    pair=list(pair), agents=list(reversed(pair)) if reverse else list(pair), reversed=reverse,
                    interval=k, seeds=seeds))
    switching = len(pairs) * 4 * count
    return dict(policies=ids, pairs=[list(p) for p in pairs], seed_blocks=count,
        switching_episodes=switching, solo_episodes=len(ids)*count, total_episodes=len(jobs),
        primary_contrasts=len(pairs)*4*3, jobs=jobs, serve_rule=RULE,
        orientation_rule="parity(seed index + pair index + interval index); 50 starts each per 100 episodes",
        analysis="joint common-seed-block bootstrap across pairs/frequencies; fixed Bonferroni family of all three references",
        execution_enabled=False)


class DiagnosticPolicy(ServingPolicy):
    def act(self, observation: Any, epsilon: float) -> int:
        env = self.binding.environment
        env.waiting_greedy = self.policy.greedy(observation) if ball_state(env)["absent"] else None
        return super().act(observation, epsilon)


class DiagnosticSink(ServingSink):
    def emit(self, record: Dict[str, Any]) -> None:
        row = dict(record)
        if row["type"] == "step":
            row["waiting_greedy_action"] = self.binding.environment.waiting_greedy
        super().emit(row)


def characterize(path: Path) -> Dict[str, Any]:
    counts: Dict[str, Any] = defaultdict(lambda: dict(decisions=0, forced=0, waiting_fire=0,
                                                    waiting_greedy=Counter(), policy_actions=Counter()))
    with path.open() as stream:
        for line in stream:
            r = json.loads(line)
            if r["type"] != "step":
                continue
            c = counts[r["controller"]]
            c["decisions"] += 1
            if r["forced_serve"]:
                if r["waiting_greedy_action"] not in (0,1,2,3):
                    raise ValueError("Missing waiting-state greedy diagnostic")
                c["forced"] += 1
                c["waiting_greedy"][str(r["waiting_greedy_action"])] += 1
                c["waiting_fire"] += int(r["waiting_greedy_action"] == 1)
            else:
                if r["waiting_greedy_action"] is not None:
                    raise ValueError("Waiting diagnostic attached to active decision")
                c["policy_actions"][str(r["action"])] += 1
    for c in counts.values():
        c["waiting_greedy_fire_fraction"] = c["waiting_fire"] / c["forced"] if c["forced"] else None
    return dict(counts)


def freeze(config_path: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError("Choose a new frozen Phase-1 plan")
    config = json.loads(config_path.read_text())
    cohort = json.loads(Path(config["cohort"]).read_text())
    status = cohort_status(cohort, load_checkpoints(Path(config["manifest"])))
    if config["episodes_per_policy"] != 25 or config["seed_start"] != 80000 or config["serve_rule"] != RULE:
        raise ValueError("Phase-1 calibration differs from the staged protocol")
    fixed = dict(diagnostic_waiting_seeds=list(range(83000,83005)), diagnostic_waiting_prefix_noops=30,
        diagnostic_waiting_horizon=200, diagnostic_waiting_epsilon=0,
        copy_control_seeds=list(range(82000,82000+len(status["policies"]))), copy_control_interval=10,
        copy_control_post_handoff_decisions=50, bootstrap_seed=2026, bootstrap_repetitions=20000, confidence=.95)
    if any(config.get(k) != v for k,v in fixed.items()):
        raise ValueError("Configured diagnostics differ from their fixed implementation")
    files = list(Path("switching").glob("*.py")) + [config_path, Path(config["cohort"]), Path(config["manifest"]),
        Path("docs/breakout-staged-protocol.md"), Path("docs/breakout-validation-replay.json")]
    write_json(output, dict(created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()), configuration=config,
        cohort=cohort, cohort_status=status, files_sha256={str(p):file_hash(p) for p in sorted(files)},
        project=revision(), scope="Phase 1 only; five-policy target is not asserted complete"))


def read_plan(path: Path) -> Dict[str, Any]:
    plan = json.loads(path.read_text())
    for name, expected in plan["files_sha256"].items():
        if file_hash(Path(name)) != expected:
            raise ValueError("Frozen Phase-1 input changed: " + name)
    return plan


def waiting_probes(upstream: Any, policies: Dict[str, Any], ids: List[str]) -> List[Dict[str, Any]]:
    rows = []
    for agent in ids:
        for seed in range(83000,83005):
            env = ALEEnvironment(upstream,"Breakout",seed)
            try:
                obs = env.reset()
                seed_external(seed+1000000)
                for _ in range(30):
                    obs, reward, done, _ = env.step(0)
                    if reward or done or not ball_state(env)["absent"]:
                        raise ValueError("NOOP waiting probe did not preserve ball absence")
                initial = observation_hash(obs)
                first_fire, first_moving, previous, actions = None, None, ball_state(env,True), []
                for decision in range(1,201):
                    action = policies[agent].greedy(obs)
                    # This diagnostic deliberately uses the unassisted base adapter.
                    obs, _, done, _ = env.step(action)
                    actions.append(action)
                    if action == 1 and first_fire is None:
                        first_fire = decision
                    current = ball_state(env,True)
                    if previous["present"] and current["present"] and (previous["ram_x"],previous["ram_y"]) != (current["ram_x"],current["ram_y"]):
                        first_moving = decision
                        break
                    if done:
                        break
                    previous = current
                rows.append(dict(agent=agent,environment_seed=seed,epsilon=0,waiting_prefix_noops=30,
                    initial_observation_sha256=initial,first_fire=first_fire,first_moving=first_moving,
                    censored=first_moving is None,horizon=200,actions=actions))
            finally:
                env.close()
    return rows


def run_phase1(plan_path: Path, output: Path) -> None:
    plan = read_plan(plan_path)
    config, ids = plan["configuration"], plan["cohort_status"]["policies"]
    exp = Experiment("Breakout","calibration",tuple(EpisodeSeed(n,n+1000000,n+2000000)
        for n in range(80000,80025)),tuple(Condition(a,"solo",(a,)) for a in ids))
    args = argparse.Namespace(manifest=Path(config["manifest"]),upstream=Path("third_party/atari-agents"))
    upstream, entries, policies, environment = runtime(args,exp)
    if (not dependency_report()["compatible"] or environment != json.loads(Path("docs/breakout-validation-replay.json").read_text())["environment"]):
        raise ValueError("Use the original-dependency validated Linux environment")
    output.mkdir(parents=True,exist_ok=False)
    hashes = {a:entries[a].sha256 for a in ids}
    env_hash = hashlib.sha256(json.dumps(environment,sort_keys=True).encode()).hexdigest()
    weights_hash = hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    manifest: Dict[str,Any] = dict(status="running",configuration=asdict(exp),configuration_sha256=exp.digest(),
        checkpoint_hashes=hashes,checkpoint_set_sha256=weights_hash,environment=environment,
        environment_sha256=env_hash,dependencies=dependency_report(),project=revision(),serve_rule=RULE,
        plan_sha256=file_hash(plan_path),cohort_status=plan["cohort_status"],started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()))
    write_json(output/"run.json",manifest)
    binding = Binding()
    def factory(seed: int) -> Any:
        binding.environment = ServingEnvironment(upstream,"Breakout",seed)
        return binding.environment
    metadata = dict(checkpoint_hashes=hashes,checkpoint_set_sha256=weights_hash,environment_sha256=env_hash)
    sink = JsonlSink(output/"records.jsonl",max_bytes=2*1024**3,metadata=metadata)
    wrapped = {a:DiagnosticPolicy(p,binding) for a,p in policies.items()}
    started = time.monotonic()
    try:
        runner = EvaluationRunner(factory,wrapped,DiagnosticSink(sink,binding),deadline=started+900)
        runner.run(exp)
        sink.close()
        print(json.dumps(dict(phase="solo_rollouts_complete",episodes=len(ids)*25)),flush=True)
        controls = []
        control_sink = JsonlSink(output/"control-traces.jsonl",metadata=metadata)
        try:
            for i,agent in enumerate(ids):
                alias = agent+"-copy"
                wrapped[alias] = DiagnosticPolicy(policies[agent].identical_copy(),binding)
                check_exp = replace(exp,seeds=(EpisodeSeed(82000+i,1082000+i,2082000+i),))
                checker = EvaluationRunner(factory,wrapped,DiagnosticSink(control_sink,binding))
                controls.append(dict(agent=agent,**checker.verify_self_switch(check_exp,agent,alias,10,50)))
        finally:
            control_sink.close()
        probes = waiting_probes(upstream,policies,ids)
        manifest.update(status="complete",elapsed_seconds=time.monotonic()-started,
            records_sha256=file_hash(output/"records.jsonl"),control_records_sha256=file_hash(output/"control-traces.jsonl"),
            self_switch_controls=controls)
        write_json(output/"run.json",manifest)
        audited,episodes = audit_serves(output)
        summaries = analysis.summarize(episodes,2026,20000,.05)
        report = dict(stage="Phase 1 calibration",cohort_status=plan["cohort_status"],return_summaries=summaries,
            policy_characteristics=characterize(output/"records.jsonl"),waiting_probes=probes,
            self_switch_controls=controls,serve_rule=RULE,audit_passed=True,
            interpretation="25-episode pointwise intervals; calibration, not score-equivalence evidence; no Phase-2 outcomes collected")
        directory = output/"analysis"
        write_json(directory/"phase1-report.json",report)
        analysis.write_tables(summaries,directory)
        write_json(directory/"run.json",audited)
        write_json(directory/"frozen-plan.json",plan)
        (directory/"episodes.jsonl").write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in episodes))
        names = sorted(p.name for p in directory.iterdir())
        write_json(directory/"bundle.json",dict(files_sha256={n:file_hash(directory/n) for n in names}))
        print(json.dumps(dict(status="complete",available_policies=len(ids),episodes=len(episodes),phase2_started=False)),flush=True)
    except BaseException as error:
        sink.close()
        manifest.update(status="failed",error=str(error))
        raise
    finally:
        write_json(output/"run.json",manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("inventory","freeze-phase1","phase1","plan-phase2","reproduce-phase1"))
    parser.add_argument("--cohort",type=Path,default=Path("configs/breakout-staged-cohort.json"))
    parser.add_argument("--manifest",type=Path,default=Path("configs/checkpoints.json"))
    parser.add_argument("--config",type=Path)
    parser.add_argument("--plan",type=Path)
    parser.add_argument("--phase1",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.command in ("inventory","plan-phase2"):
        cohort = json.loads(args.cohort.read_text())
        status = cohort_status(cohort,load_checkpoints(args.manifest))
        if args.command == "inventory":
            write_json(args.output,status)
            print(json.dumps(status,indent=2))
        else:
            if not status["complete"]:
                raise ValueError(f'Phase 2 cannot launch: {status["missing"]} independent policies are missing')
            if args.phase1 is None:
                raise ValueError("Phase 2 requires complete audited Phase-1 evidence for every policy")
            evidence = json.loads(args.phase1.read_text())
            if not evidence["audit_passed"] or set(evidence["cohort_status"]["policies"]) != set(status["policies"]):
                raise ValueError("Phase-1 evidence does not cover the complete cohort")
            design = phase2_design(status["policies"])
            design["phase1_sha256"] = file_hash(args.phase1)
            write_json(args.output,design)
    elif args.command == "freeze-phase1":
        freeze(args.config,args.output)
    elif args.command == "phase1":
        run_phase1(args.plan,args.output)
    else:
        bundle = json.loads((args.output/"bundle.json").read_text())
        for name,expected in bundle["files_sha256"].items():
            if Path(name).name != name or file_hash(args.output/name) != expected:
                raise ValueError("Phase-1 artifact changed")
        rows = analysis.read_records([args.output/"episodes.jsonl"])
        report = json.loads((args.output/"phase1-report.json").read_text())
        if not equal_serialized(analysis.summarize(rows,2026,20000,.05),report["return_summaries"]):
            raise ValueError("Phase-1 solo statistics do not reproduce")
        print(json.dumps(dict(numerical_reproduction="passed",solo_episodes=len(rows),phase2_started=False)))


if __name__ == "__main__":
    main()
