"""Exploratory probes of frozen policies on verified waiting-state recipes."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from .config import load_checkpoints
from .launch_study import ball_state, restore_recipe
from .policies import ALEEnvironment, TorchPolicy, dependency_report, load_upstream
from .runner import observation_hash
from .study import file_hash


def preference(policy: Any, observation: Any) -> Dict[str, Any]:
    with policy.torch.inference_mode():
        values = policy.model(observation)[0].tolist()
    action = max(range(len(values)), key=lambda a: values[a])
    return dict(q=values, greedy=action, fire_rank=1 + sum(v > values[1] for v in values),
                best_minus_fire=max(values) - values[1])


def continuation(env: Any, observation: Any, policy: Any, horizon: int) -> Dict[str, Any]:
    actions: List[int] = []
    observations = {observation_hash(observation)}
    first_fire = first_ball = first_reward = None
    reward_sum = 0.0
    trace = hashlib.sha256()
    initial = preference(policy, observation)
    paddle = int(env.wrapped.ale.getRAM()[72])
    for decision in range(1, horizon + 1):
        action = policy.greedy(observation)
        actions.append(action)
        observation, reward, done, _ = env.step(action)
        digest = observation_hash(observation)
        observations.add(digest)
        trace.update(json.dumps([action, digest, reward, done, env.status()], sort_keys=True).encode())
        reward_sum += reward
        if action == 1 and first_fire is None:
            first_fire = decision
        if ball_state(env)["present"] and first_ball is None:
            first_ball = decision
        if reward and first_reward is None:
            first_reward = decision
        if done:
            break
    return dict(initial=initial, initial_paddle_ram72=paddle, actions=actions,
                first_fire=first_fire, first_ball=first_ball, first_reward=first_reward,
                return_=reward_sum, observation_count=len(observations), trace_sha256=trace.hexdigest(),
                final_status=env.status())


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    result = {}
    for treatment in sorted({r["treatment"] for r in rows}):
        group = [r for r in rows if r["treatment"] == treatment]
        times = [r["first_fire"] for r in group if r["first_fire"] is not None]
        result[treatment] = dict(n=len(group), served=sum(r["first_ball"] is not None for r in group),
            fired=sum(r["first_fire"] is not None for r in group),
            first_fire_observed=sorted(times),
            mean_return=sum(r["return_"] for r in group) / len(group),
            constant_observation=sum(r["observation_count"] == 1 for r in group),
            initial_greedy=dict(Counter(str(r["initial"]["greedy"]) for r in group)),
            fire_ranks=dict(Counter(str(r["initial"]["fire_rank"]) for r in group)))
    return result


def audit_exploration(original: Any, policy: Any, bank: Path, cases: List[Dict[str, Any]],
                      records: Path, output: Path) -> None:
    """Replay original upstream epsilon-greedy draws up to each first actual serve."""
    import torch
    metadata = json.loads((records.parent / "run.json").read_text())
    if file_hash(records) != metadata["records_sha256"]:
        raise ValueError("Original continuation trace checksum mismatch")
    indexed = {r["case_id"]: r for r in cases}
    results = []
    cache: Dict[str, Any] = {}

    class CachedModel:
        action_no = 4

        def __call__(self, obs: Any) -> Any:
            key = observation_hash(obs)
            if key not in cache:
                with torch.inference_mode():
                    cache[key] = policy.model(obs)
            return cache[key]

    model = CachedModel()
    env, active = None, False
    try:
        for line in records.open():
            row = json.loads(line)
            if row["type"] == "branch_start":
                active = (row["case_id"] in indexed and row["stage"] == "natural" and row["branch"] == "continue")
                if not active:
                    continue
                if env is not None:
                    env.close()
                state = indexed[row["case_id"]]
                path = bank / state["snapshot_file"]
                if file_hash(path) != state["snapshot_sha256"]:
                    raise ValueError("Saved-state checksum mismatch")
                payload = torch.load(path, map_location="cpu")
                env = ALEEnvironment(original, "Breakout", payload["seed"])
                obs = restore_recipe(env, payload)
                result: Dict[str, Any] = dict(case_id=row["case_id"], verified_decisions=0,
                    exploration_events=[], first_fire=None, first_ball=None)
                results.append(result)
            elif active and row["type"] == "step":
                assert env is not None
                rng = torch.get_rng_state()
                exploratory = torch.rand((1,)).item() < .001
                torch.set_rng_state(rng)
                action, _ = original._epsilon_greedy(obs, model, eps=.001)
                greedy = int(model(obs).max(1)[1].item())
                if action != row["action"]:
                    raise ValueError("Upstream exploration replay differs from logged action")
                if exploratory:
                    result["exploration_events"].append(dict(decision=result["verified_decisions"] + 1,
                        action=action, greedy=greedy))
                if action == 1 and result["first_fire"] is None:
                    result["first_fire"] = dict(decision=result["verified_decisions"] + 1, exploratory=exploratory,
                                                greedy=greedy)
                obs, reward, done, _ = env.step(action)
                if (observation_hash(obs) != row["observation_sha256"] or reward != row["reward"]
                        or done != row["done"] or env.status()["frames"] != row["frames"]
                        or env.status()["lives"] != row["lives"]):
                    raise ValueError("Original continuation trajectory replay differs")
                result["verified_decisions"] += 1
                if ball_state(env)["present"]:
                    result["first_ball"] = result["verified_decisions"]
                    active = False
        if len(results) != len(cases) or len({r["case_id"] for r in results}) != len(cases):
            raise ValueError("Incomplete waiting-state exploration audit")
    finally:
        if env is not None:
            env.close()
    report = dict(cases=results, records_sha256=metadata["records_sha256"], unique_observations=len(cache),
        served=sum(r["first_ball"] is not None for r in results),
        exploratory_first_fire=sum(r["first_fire"] is not None and r["first_fire"]["exploratory"] for r in results),
        greedy_first_fire=sum(r["first_fire"] is not None and not r["first_fire"]["exploratory"] for r in results),
        verified_decisions=sum(r["verified_decisions"] for r in results))
    (output / "exploration-audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}), flush=True)


def main() -> None:
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=Path("results/breakout-controlled-launch/bank"))
    parser.add_argument("--case", default="seed0-50000")
    parser.add_argument("--check-launch", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--audit-records", type=Path)
    args = parser.parse_args()
    if args.horizon < 1:
        raise ValueError("Horizon must be positive")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    original = load_upstream(Path("third_party/atari-agents"))
    entries = load_checkpoints(Path("configs/checkpoints.json"))
    policies = {name: TorchPolicy(original, entries[name], 4) for name in ("seed0", "seed2")}
    cases = [json.loads(line) for line in (args.bank / "bank.jsonl").read_text().splitlines()]
    cases = [c for c in cases if c.get("source") == "seed0" and c.get("context") == "waiting_launch"]
    if args.check_launch:
        cases = [c for c in cases if c["case_id"] == args.case]
    if not cases or (not args.check_launch and args.output is None):
        raise ValueError("Select verified waiting states and provide --output")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    if args.audit_records:
        audit_exploration(original, policies["seed0"], args.bank, cases, args.audit_records, args.output)
        return
    rows, histories, sweep, parity = [], [], [], []
    treatments = [("seed0", "seed0", []), ("seed2", "seed2", []),
                  ("left1_seed0", "seed0", [3]), ("left20_seed0", "seed0", [3] * 20),
                  ("right20_seed0", "seed0", [2] * 20), ("noop20_seed0", "seed0", [0] * 20)]
    if args.check_launch:
        treatments = treatments[:1]
    for index, case in enumerate(cases):
        path = args.bank / case["snapshot_file"]
        if file_hash(path) != case["snapshot_sha256"]:
            raise ValueError("State file digest mismatch")
        payload = torch.load(path, map_location="cpu")
        env = ALEEnvironment(original, "Breakout", payload["seed"])
        try:
            obs = restore_recipe(env, payload)
            if not ball_state(env)["absent"]:
                raise ValueError("Expected verified absent ball")
            if index == 0:
                environment = env.metadata()
                for name in policies:
                    reference = original.AtariNet(4)
                    reference.load_state_dict(original._load_checkpoint(entries[name].path)["estimator_state"])
                    reference.eval()
                    with torch.inference_mode():
                        parity.append(dict(agent=name, equal=torch.equal(reference(obs), policies[name].model(obs)),
                                           upstream_greedy=original._epsilon_greedy(obs, reference, eps=0)[0],
                                           runner_greedy=policies[name].greedy(obs)))
            repeated = obs[:, -1:].repeat(1, 4, 1, 1)
            zero = torch.zeros_like(obs)
            zero[:, -1] = obs[:, -1]
            histories.append(dict(case_id=case["case_id"], preferences={name: {
                label: preference(policy, view) for label, view in
                (("original", obs), ("repeat_last", repeated), ("reverse", obs.flip(1)), ("zero_pad", zero))}
                for name, policy in policies.items()}))
            for label, name, forced in treatments:
                obs = restore_recipe(env, payload)
                for action in forced:
                    obs, reward, done, _ = env.step(action)
                    if reward or done or not ball_state(env)["absent"] or env.status()["lives"] != payload["status"]["lives"]:
                        raise ValueError("Paddle intervention unexpectedly changed launch/life/reward state")
                row = continuation(env, obs, policies[name], 30 if args.check_launch else args.horizon)
                row.update(case_id=case["case_id"], treatment=label, snapshot_sha256=case["snapshot_sha256"],
                           forced_actions=forced)
                rows.append(row)
                if args.output:
                    with (args.output / "probes.jsonl").open("a") as stream:
                        stream.write(json.dumps(row, sort_keys=True) + "\n")
                if args.check_launch:
                    print(json.dumps(row), flush=True)
                    assert row["first_ball"] is not None, "seed0 failed to serve within 30 greedy decisions"
            if index == 0 and not args.check_launch:
                obs = restore_recipe(env, payload)
                for step, action in enumerate([3] * 40 + [2] * 40 + [3] * 40):
                    obs, reward, done, _ = env.step(action)
                    if reward or done or not ball_state(env)["absent"]:
                        raise ValueError("Paddle sweep must retain waiting state")
                    sweep.append(dict(step=step + 1, forced_action=action,
                        paddle_ram72=int(env.wrapped.ale.getRAM()[72]), observation_sha256=observation_hash(obs),
                        preferences={name: preference(policy, obs) for name, policy in policies.items()}))
        finally:
            env.close()
        if (index + 1) % 10 == 0:
            print(json.dumps(dict(completed=index + 1, total=len(cases))), flush=True)
    if args.output:
        output = dict(summary=summarize(rows), history_preferences=histories, sweep=sweep, parity=parity,
            horizon=args.horizon, epsilon=0, bank_sha256=file_hash(args.bank / "bank.jsonl"),
            checkpoints={name: entries[name].sha256 for name in policies}, environment=environment,
            dependencies=dependency_report(), exploratory=True)
        (args.output / "diagnosis.json").write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
        print(json.dumps(output["summary"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
