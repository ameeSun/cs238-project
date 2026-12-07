"""Reconcile all panel traces independently of the role adapter and estimator."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import re


def digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def interpretation(name, t):
    if name.startswith("solo-"):
        agent = name[5:]
        return agent, [agent, agent]
    match = re.fullmatch(r"k(1|100)-(seed[012])-(seed[012])-start-(seed[012])", name)
    if not match:
        raise ValueError("Unknown branch name")
    interval, a, b, start = match.groups()
    if start not in (a, b) or a >= b:
        raise ValueError("Invalid policy pair")
    other = b if start == a else a
    return start if (t//int(interval))%2 == 0 else other, [a, b]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/breakout-recovery-panel-final"))
    parser.add_argument("--output", type=Path, default=Path("data/breakout-recovery-panel-final/trace-audit.json"))
    args = parser.parse_args()
    meta = json.loads((args.source / "run.json").read_text())
    if meta["status"] != "complete":
        raise ValueError("Panel is incomplete")
    for name, expected in meta["output_sha256"].items():
        if digest_file(args.source / name) != expected:
            raise ValueError("Changed panel artifact: "+name)
    agents = meta["configuration"]["agents"]
    bank = {r["case_id"]: r for r in map(json.loads, (args.source / "bank.jsonl").read_text().splitlines())}
    pairs = {r["case_id"]: r for r in map(json.loads, (args.source / "paired.jsonl").read_text().splitlines())}
    for state in bank.values():
        if state["eligible"] and digest_file(args.source / state["snapshot_file"]) != state["snapshot_sha256"]:
            raise ValueError("Durable state changed")
    prefix_counts, prefix_returns, prefix_frames = {}, {}, {}
    seen, initial_blocks = set(), {}
    prefixes = continuation_steps = 0
    current = None
    for trace in sorted((args.source / "shards").glob("*/records.jsonl")):
        shard = str(trace.parent.relative_to(args.source))
        with trace.open() as stream:
            for line in stream:
                row = json.loads(line)
                identity = row["case_id"]
                state = bank[identity]
                if state["shard"] != shard or row["source"] != state["source"]:
                    raise ValueError("Trace assigned to wrong source or shard")
                if row["type"] == "prefix":
                    d = prefix_counts.get(identity, 0)
                    if row["decision"] != d or (row["forced_serve"] and row["action"] != 1):
                        raise ValueError("Source action prefix is inconsistent")
                    if not 0 < row["frames"]-prefix_frames.get(identity, 0) <= 4:
                        raise ValueError("Source episode clock changed")
                    prefix_counts[identity] = d+1
                    prefix_returns[identity] = prefix_returns.get(identity, 0)+row["reward"]
                    prefix_frames[identity] = row["frames"]
                    prefixes += 1
                elif row["type"] == "branch_start":
                    if current is not None or row["observation_sha256"] != state["observation_sha256"] or row["native_sha256"] != state["native_sha256"] or row["status"] != state["status"] or row["decisions"] != state["decisions"]:
                        raise ValueError("Unequal branch starting state")
                    current = (identity, row["branch"])
                    steps, total, handoffs, forced_count = 0, 0, 0, 0
                    previous, status = state["ball"], state["status"]
                    outcome = resolution = at_resolution = last_controller = None
                    digest, block_digest = hashlib.sha256(), hashlib.sha256()
                elif row["type"] == "step":
                    if current != (identity, row["branch"]) or row["t"] != steps:
                        raise ValueError("Noncontiguous branch trajectory")
                    expected, roles = interpretation(row["branch"], steps)
                    if row["controller"] != expected or row["roles"] != roles:
                        raise ValueError("Actual controller does not match the declared pair")
                    if row["forced_serve"] != previous["absent"] or (row["forced_serve"] and row["action"] != 1):
                        raise ValueError("Continuation serve rule changed")
                    if not 0 < row["frames"]-status["frames"] <= 4:
                        raise ValueError("Continuation clock changed")
                    handoffs += int(last_controller is not None and expected != last_controller)
                    last_controller = expected
                    if outcome is None:
                        ball = row["ball"]
                        if row["lives"] < state["status"]["lives"] or row["done"] or ball["absent"]:
                            outcome = "miss"
                        elif previous["present"] and ball["present"] and min(previous["y"], ball["y"]) >= 100 and ball["y"] < previous["y"]:
                            outcome = "rebound"
                        elif steps+1 == meta["configuration"]["endpoint_horizon"]:
                            outcome = "unresolved"
                        if outcome is not None:
                            resolution, at_resolution = steps+1, handoffs
                    physics = {k: row[k] for k in ("t", "action", "reward", "forced_serve", "observation_sha256", "done", "ball", "frames", "lives", "termination_reason")}
                    encoded = json.dumps(physics, sort_keys=True).encode()
                    digest.update(encoded)
                    if steps < 100:
                        block_digest.update(encoded)
                    total += row["reward"]
                    forced_count += row["forced_serve"]
                    steps += 1
                    continuation_steps += 1
                    previous, status = row["ball"], row
                elif row["type"] == "branch_end":
                    if current != (identity, row["branch"]):
                        raise ValueError("Unexpected branch end")
                    expected = dict(decisions=steps, return_=total, outcome=outcome, success=int(outcome == "rebound"),
                        resolution_decision=resolution, handoffs_before_resolution=at_resolution, handoffs=handoffs,
                        forced_serve_decisions=forced_count, life_losses=state["status"]["lives"]-status["lives"], trace_sha256=digest.hexdigest())
                    indexed = pairs[identity]["outcomes"][row["branch"]]
                    if any(row[k] != v or indexed[k] != v for k,v in expected.items()):
                        raise ValueError("Paired result does not reconcile with action trace")
                    if steps != meta["configuration"]["continuation_horizon"] and not status["done"]:
                        raise ValueError("Premature branch stop")
                    if current in seen:
                        raise ValueError("Repeated branch")
                    initial_blocks[current] = block_digest.hexdigest()
                    if row["branch"].startswith("k100-"):
                        start, _ = interpretation(row["branch"], 0)
                        if initial_blocks[(identity, "solo-"+start)] != block_digest.hexdigest():
                            raise ValueError("K=100 differs from its starting solo before a handoff")
                    seen.add(current)
                    current = None
                else:
                    raise ValueError("Unexpected trace record")
    expected_grid = set()
    for identity, state in bank.items():
        if prefix_counts[identity] != state["decisions"] or prefix_returns[identity] != state["prefix_return"] or prefix_frames[identity] != state["status"]["frames"]:
            raise ValueError("Indexed source prefix differs")
        if state["eligible"]:
            names = ["solo-"+a for a in agents]
            for a,b in itertools.combinations(agents, 2):
                if state["source"] in (a,b):
                    names += [f"k{k}-{a}-{b}-start-{s}" for k in (1,100) for s in (a,b)]
            expected_grid.update((identity, n) for n in names)
    if current is not None or seen != expected_grid:
        raise ValueError("Incomplete or unexpected panel branch grid")
    report = dict(passed=True, attempted=len(bank), states=len(pairs), branches=len(seen), prefix_decisions=prefixes,
        continuation_decisions=continuation_steps, independent_training_runs=len(agents),
        checks="Artifact and durable-snapshot hashes; eleven branches per eligible source; actual pair/controller roles; equal indexed initial states; clocks; continuation serves; operational endpoints; returns; trace digests; K=100 initial solo block equality")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
