"""Paired, source-stratified analysis for the three-policy recovery panel."""

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List

from .cli import write_json
from .recovery_panel import AGENTS, PAIRS, branches, read_rows, solo, switching
from .study import file_hash


def validate(rows: List[Dict[str, Any]], bank: List[Dict[str, Any]], config: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    expected = {(source, base+i) for source, base in config["source_seed_bases"].items()
                for i in range(config["attempts_per_source"])}
    if len(bank) != len(expected) or {(r["source"], r["environment_seed"]) for r in bank} != expected:
        raise ValueError("Incomplete or duplicated source cohort")
    if len({r["case_id"] for r in bank}) != len(bank) or len({r["case_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate source episodes")
    indexed = {r["case_id"]: r for r in bank if r["eligible"]}
    if {r["case_id"] for r in rows} != set(indexed):
        raise ValueError("Paired grid differs from eligible states")
    for row in rows:
        reference = indexed[row["case_id"]]
        if any(row[k] != reference[k] for k in reference):
            raise ValueError("Paired case differs from state index")
        if set(row["outcomes"]) != {b.name for b in branches(row["source"])}:
            raise ValueError("Incomplete or unexpected branch grid")
        for outcome in row["outcomes"].values():
            if (outcome["success"] not in (0, 1) or outcome["success"] != int(outcome["outcome"] == "rebound")
                    or outcome["outcome"] not in ("rebound", "miss", "unresolved") or not math.isfinite(outcome["return_"])):
                raise ValueError("Invalid continuation outcome")
    return {a: sorted([r for r in rows if r["source"] == a], key=lambda r: r["case_id"]) for a in AGENTS}


def statistics(rows: List[Dict[str, Any]], bank: List[Dict[str, Any]], config: Dict[str, Any]) -> Dict[str, Any]:
    import numpy as np
    groups = validate(rows, bank, config)
    rng = np.random.default_rng(config["bootstrap_seed"])
    repetitions = config["bootstrap_repetitions"]
    # The SAME episode resamples are reused for every pair sharing this source.
    indices = {a: rng.integers(0, len(g), (repetitions, len(g))) for a, g in groups.items() if g}

    def difference(pair: Any, baseline: str, metric: str, alpha: float) -> Dict[str, Any]:
        values, boots = [], []
        for source in pair:
            if not groups[source]:
                return dict(estimable=False, reason="A source distribution has no eligible states")
            x = np.asarray([.5*sum(r["outcomes"][switching(pair, 1, start)][metric] for start in pair)
                            - r["outcomes"][solo(baseline)][metric] for r in groups[source]], dtype=float)
            values.append(x)
            boots.append(x[indices[source]].mean(axis=1))
        lo, hi = np.quantile(.5*(boots[0]+boots[1]), [alpha/2, 1-alpha/2])
        return dict(estimable=True, mean_delta=float(.5*(values[0].mean()+values[1].mean())),
                    ci_low=float(lo), ci_high=float(hi), counts={s: len(groups[s]) for s in pair},
                    constant_within_sources=all(bool((v == v[0]).all()) for v in values))

    pairs: Dict[str, Any] = {}
    for pair in PAIRS:
        key = "-".join(pair)
        primary = {a: difference(pair, a, "success", .05/6) for a in pair}
        secondary_return = {a: difference(pair, a, "return_", .05) for a in pair}
        selected = [r for a in pair for r in groups[a]]
        names = [solo(a) for a in pair] + [switching(pair, k, a) for k in (1, 100) for a in pair]
        descriptions: Dict[str, Any] = {}
        for subset in ("all", *pair, "large_gap", "small_gap"):
            cases = selected if subset == "all" else [r for r in selected if
                (r["large_gap"] if subset == "large_gap" else not r["large_gap"] if subset == "small_gap" else r["source"] == subset)]
            descriptions[subset] = dict(states=len(cases), source_counts={a: sum(r["source"] == a for r in cases) for a in pair}, branches={})
            for name in names:
                outcomes = [r["outcomes"][name] for r in cases]
                descriptions[subset]["branches"][name] = dict(states=len(outcomes),
                    recovery_rate=float(np.mean([o["success"] for o in outcomes])) if outcomes else None,
                    mean_return=float(np.mean([o["return_"] for o in outcomes])) if outcomes else None,
                    unresolved=sum(o["outcome"] == "unresolved" for o in outcomes),
                    exposed_before_resolution=sum(o["handoffs_before_resolution"] > 0 for o in outcomes),
                    exposed_in_continuation=sum(o["handoffs"] > 0 for o in outcomes))
        illustrations: Dict[str, Any] = {"better_than_both": [], "worse_than_both": []}
        for row in selected:
            switched = .5*sum(row["outcomes"][switching(pair, 1, a)]["success"] for a in pair)
            solos = [row["outcomes"][solo(a)]["success"] for a in pair]
            if switched > max(solos):
                illustrations["better_than_both"].append(row["case_id"])
            if switched < min(solos):
                illustrations["worse_than_both"].append(row["case_id"])
        pairs[key] = dict(agents=list(pair), primary=primary, secondary_return=secondary_return,
            descriptive=descriptions, illustrative_cases=illustrations,
            higher_recovery_than_both_established=all(v.get("estimable") and v["ci_low"] > 0 and not v["constant_within_sources"] for v in primary.values()))

    matrices: Dict[str, Any] = {}
    for source in AGENTS:
        matrices[source] = {}
        for receiver in AGENTS:
            entry: Dict[str, Any] = {"states": len(groups[source])}
            for metric in ("success", "return_"):
                x = np.asarray([r["outcomes"][solo(receiver)][metric] for r in groups[source]], dtype=float)
                if len(x):
                    lo, hi = np.quantile(x[indices[source]].mean(axis=1), [.025, .975])
                    entry[metric] = dict(mean=float(x.mean()), ci_low=float(lo), ci_high=float(hi),
                                         constant=bool((x == x[0]).all()))
                else:
                    entry[metric] = None
            matrices[source][receiver] = entry
    return dict(pairs=pairs, solo_source_receiver_matrices=matrices,
        eligibility={a: dict(attempted=sum(r["source"] == a for r in bank), eligible=len(groups[a])) for a in AGENTS},
        primary_family="Three pairs × two constituent-solo contrasts = six; Bonferroni two-sided alpha=.05/6 per interval",
        resampling="Common source-episode index matrices reused across all pairs; every branch stays with its source episode; each pair weights its two sources equally",
        secondary_intervals="Pointwise exploratory 95%; matrices/subgroups do not establish home advantage or training-state coverage",
        independent_training_runs=3)


def analyze(source: Path, output: Path) -> None:
    meta = json.loads((source / "run.json").read_text())
    if meta["status"] != "complete" or meta["configuration"]["phase"] != "final":
        raise ValueError("Require a complete final panel")
    portable = (source / "bundle.json").exists()
    if portable:
        for name, digest in json.loads((source / "bundle.json").read_text())["files_sha256"].items():
            if file_hash(source / name) != digest:
                raise ValueError("Portable panel artifact changed: " + name)
    for name, digest in meta["output_sha256"].items():
        if portable and name.startswith("shards/") and not (source / name).exists():
            continue
        if file_hash(source / name) != digest:
            raise ValueError("Raw panel artifact changed: " + name)
    report = statistics(read_rows(source / "paired.jsonl"), read_rows(source / "bank.jsonl"), meta["configuration"])
    output.mkdir(parents=True, exist_ok=True)
    for name in ("run.json", "bank.jsonl", "paired.jsonl"):
        if (source / name).resolve() != (output / name).resolve():
            (output / name).write_bytes((source / name).read_bytes())
    write_json(output / "statistics.json", report)
    write_json(output / "bundle.json", dict(files_sha256={name: file_hash(output / name) for name in
        ("run.json", "bank.jsonl", "paired.jsonl", "statistics.json")},
        excluded="Raw source-shard traces and durable snapshots; portable reproduction validates statistics, not emulator replay"))
    print(json.dumps(dict(eligibility=report["eligibility"], primary={p: r["primary"] for p, r in report["pairs"].items()})), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.source, args.output)


if __name__ == "__main__":
    main()
