"""Independently reconcile the saved recovery traces, indexed states, and outcomes."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/breakout-recovery-final"))
    parser.add_argument("--output", type=Path, default=Path("data/breakout-recovery-final/trace-audit.json"))
    args = parser.parse_args()
    meta = json.loads((args.source / "run.json").read_text())
    if meta["status"] != "complete":
        raise ValueError("Source run is not complete")
    for name, digest in meta["output_sha256"].items():
        if hashlib.sha256((args.source / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Changed run artifact")
    bank = {r["case_id"]: r for r in map(json.loads, (args.source / "bank.jsonl").read_text().splitlines())}
    pairs = {r["case_id"]: r for r in map(json.loads, (args.source / "paired.jsonl").read_text().splitlines())}
    prefix_counts, prefix_returns = {}, {}
    seen = set()
    initial_block_hashes = {}
    current = None
    branch_steps = total_steps = prefixes = 0
    with (args.source / "records.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            identity = row["case_id"]
            state = bank[identity]
            if row["type"] == "prefix":
                d = prefix_counts.get(identity, 0)
                if row["decision"] != d:
                    raise ValueError("Noncontiguous prefix")
                prefix_counts[identity] = d+1
                prefix_returns[identity] = prefix_returns.get(identity, 0)+row["reward"]
                prefixes += 1
            elif row["type"] == "branch_start":
                if current is not None or row["observation_sha256"] != state["observation_sha256"] or row["native_sha256"] != state["native_sha256"] or row["status"] != state["status"] or row["decisions"] != state["decisions"]:
                    raise ValueError("Unequal branch starting state")
                current = (identity, row["branch"])
                branch_steps, total, handoffs, forced_count = 0, 0, 0, 0
                previous, status = state["ball"], state["status"]
                outcome, resolution, handoffs_at_resolution, last_controller = None, None, None, None
                digest = hashlib.sha256()
                initial_block = hashlib.sha256()
            elif row["type"] == "step":
                branch = row["branch"]
                if current != (identity, branch) or row["t"] != branch_steps:
                    raise ValueError("Noncontiguous continuation")
                if branch.startswith("solo"):
                    expected = "seed"+branch[-1]
                else:
                    interval, start = branch.split("-start")
                    parity = (branch_steps//int(interval[1:]))%2
                    expected = "seed"+str(int(start) if parity == 0 else 2-int(start))
                if row["controller"] != expected or row["forced_serve"] != previous["absent"] or (row["forced_serve"] and row["action"] != 1):
                    raise ValueError("Schedule or common-serve violation")
                handoffs += int(last_controller is not None and last_controller != expected)
                last_controller = expected
                if not 0 < row["frames"]-status["frames"] <= 4:
                    raise ValueError("Episode clock changed at a handoff")
                if outcome is None:
                    ball = row["ball"]
                    if row["lives"] < state["status"]["lives"] or row["done"] or ball["absent"]:
                        outcome = "miss"
                    elif previous["present"] and ball["present"] and min(previous["y"], ball["y"]) >= 100 and ball["y"] < previous["y"]:
                        outcome = "rebound"
                    elif branch_steps+1 == meta["configuration"]["endpoint_horizon"]:
                        outcome = "unresolved"
                    if outcome is not None:
                        resolution, handoffs_at_resolution = branch_steps+1, handoffs
                physics = {k: row[k] for k in ("t", "action", "reward", "forced_serve", "observation_sha256", "done", "ball", "frames", "lives", "termination_reason")}
                digest.update(json.dumps(physics, sort_keys=True).encode())
                if branch_steps < 100:
                    initial_block.update(json.dumps(physics, sort_keys=True).encode())
                total += row["reward"]
                forced_count += row["forced_serve"]
                branch_steps += 1
                total_steps += 1
                previous, status = row["ball"], row
            elif row["type"] == "branch_end":
                if current != (identity, row["branch"]):
                    raise ValueError("Unexpected branch end")
                expected = dict(trace_sha256=digest.hexdigest(), decisions=branch_steps, return_=total,
                                handoffs=handoffs, forced_serve_decisions=forced_count, outcome=outcome,
                                success=int(outcome == "rebound"), resolution_decision=resolution,
                                handoffs_before_resolution=handoffs_at_resolution,
                                life_losses=state["status"]["lives"]-status["lives"])
                indexed = pairs[identity]["outcomes"][row["branch"]]
                if any(row[k] != v or indexed[k] != v for k, v in expected.items()):
                    raise ValueError("Trace and paired outcome disagree")
                if branch_steps != meta["configuration"]["continuation_horizon"] and not status["done"]:
                    raise ValueError("Premature continuation stop")
                if current in seen:
                    raise ValueError("Repeated branch")
                initial_block_hashes[current] = initial_block.hexdigest()
                if row["branch"].startswith("k100"):
                    baseline = (identity, "solo"+row["branch"][-1])
                    if initial_block_hashes[baseline] != initial_block.hexdigest():
                        raise ValueError("K=100 altered physics before its first handoff")
                seen.add(current)
                current = None
            else:
                raise ValueError("Unknown trace record")
    if current is not None or len(seen) != len(pairs)*6:
        raise ValueError("Incomplete branch grid")
    for identity, state in bank.items():
        if prefix_counts[identity] != state["decisions"] or prefix_returns[identity] != state["prefix_return"]:
            raise ValueError("Source prefix does not match state bank")
    report = dict(passed=True, attempted=len(bank), matched_states=len(pairs), branches=len(seen),
                  prefix_decisions=prefixes, continuation_decisions=total_steps,
                  checks="File hashes; six branches per eligible source episode; exact indexed starting states; scheduled controllers; shared episode clock; forced serves; primary outcomes; returns; life losses; trajectory digests; administrative horizon; K=100 matches its starting solo through the first 100 decisions")
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
