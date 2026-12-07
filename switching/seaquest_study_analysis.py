"""Joint seed-block full-game inference and source-episode paired inference."""

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List

from .cli import write_json
from .seaquest_study import full_jobs, pairs
from .study import file_hash


def read_rows(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def estimate(values: Any, indices: Any, alpha: float) -> Dict[str, Any]:
    import numpy as np
    if not len(values):
        return dict(estimable=False,reason="No eligible source episodes")
    boots = values[indices].mean(axis=1)
    lo,hi = np.quantile(boots,[alpha/2,1-alpha/2])
    return dict(estimable=True,mean=float(values.mean()),ci_low=float(lo),ci_high=float(hi),
                episodes=len(values),constant=bool((values==values[0]).all()))


def full_statistics(rows: List[Dict[str, Any]], config: Dict[str, Any]) -> Dict[str, Any]:
    import numpy as np
    expected = {(j["name"],j["seed"]):j for j in full_jobs(config)}
    observed = {}
    for row in rows:
        key = (row["condition"],row["seeds"]["environment"])
        if key not in expected or key in observed or not math.isfinite(row["return_"]):
            raise ValueError("Duplicate or unexpected full-game episode")
        job = expected[key]
        order = list(reversed(job["agents"])) if job["reverse"] else job["agents"]
        if (row["controllers"] != order or row["reversed"] != job["reverse"] or row["interval"] != job["interval"]
                or row["game"] != "Seaquest" or row["epsilon"] != config["epsilon"] or not row["done"]):
            raise ValueError("Full-game episode differs from its planned condition")
        observed[key] = row
    if set(observed) != set(expected):
        raise ValueError("Full-game grid is incomplete")
    rng = np.random.default_rng(config["bootstrap_seed"])
    n = config["full_game_seed_blocks"]
    indices = rng.integers(0,n,(config["bootstrap_repetitions"],n))
    seeds = range(config["full_game_seed_start"],config["full_game_seed_start"]+n)
    names = sorted({name for name,_ in expected})
    values = {name:np.asarray([observed[name,s]["return_"] for s in seeds],dtype=float) for name in names}
    summaries = {name:estimate(x,indices,.05) for name,x in values.items()}
    comparisons = []
    for pair in pairs(config):
        a,b = pair
        for k in config["intervals"]:
            name = f"periodic-{a}-{b}-K{k}"
            references = {a:values["solo-"+a],b:values["solo-"+b],"solo_mean_descriptive":.5*(values["solo-"+a]+values["solo-"+b])}
            for baseline,x in references.items():
                delta = values[name]-x
                adjusted = estimate(delta,indices,.05/config["full_game_primary_family"])
                pointwise = estimate(delta,indices,.05)
                comparisons.append(dict(pair=list(pair),interval=k,condition=name,baseline=baseline,
                    mean_delta=adjusted["mean"],family_ci_low=adjusted["ci_low"],family_ci_high=adjusted["ci_high"],
                    pointwise_ci_low=pointwise["ci_low"],pointwise_ci_high=pointwise["ci_high"],
                    seed_blocks=n,constant=adjusted["constant"]))
    if len(comparisons) != config["full_game_primary_family"]:
        raise ValueError("Primary full-game family size differs")
    coverage = {name:dict(episodes=n,exposed=sum(observed[name,s]["handoffs"]>0 for s in seeds),
                         starting_controllers={a:sum(observed[name,s]["controllers"][0]==a for s in seeds) for a in config["agents"]})
                for name in names if not name.startswith("solo-")}
    return dict(summaries=summaries,comparisons=comparisons,handoff_coverage=coverage,episodes=len(rows),
        family="36 prespecified full-game contrasts; two-sided Bonferroni intervals; common environment-seed-block bootstrap",
        interpretation="Solo mean is a descriptive reference; pair/frequency comparisons are dependent; no general equal-skill claim")


def paired_statistics(rows: List[Dict[str, Any]], bank: List[Dict[str, Any]], config: Dict[str, Any]) -> Dict[str, Any]:
    import numpy as np
    expected = {(a,base+i) for a,base in config["paired_seed_bases"].items() for i in range(config["paired_attempts_per_source"])}
    if len(bank) != len(expected) or {(r["source"],r["seeds"]["environment"]) for r in bank} != expected:
        raise ValueError("Incomplete or duplicated source-attempt cohort")
    if len({r["episode_id"] for r in rows}) != len(rows) or len({r["episode_id"] for r in bank}) != len(bank):
        raise ValueError("Duplicate source episode")
    indexed = {r["episode_id"]:r for r in bank if r["eligible"]}
    if set(indexed) != {r["episode_id"] for r in rows}:
        raise ValueError("Paired outcomes differ from eligible snapshots")
    for row in rows:
        if any(row[k] != v for k,v in indexed[row["episode_id"]].items()) or set(row["outcomes"]) != set(config["agents"]):
            raise ValueError("Paired outcomes lack matched indexed branches")
    rng = np.random.default_rng(config["bootstrap_seed"]+1)
    directions: List[Dict[str, Any]] = []
    matrices: Dict[str, Any] = {}
    eligibility: Dict[str, Any] = {}
    for source in config["agents"]:
        selected = sorted([r for r in rows if r["source"]==source],key=lambda r:r["episode_id"])
        n = len(selected)
        eligibility[source] = dict(attempted=config["paired_attempts_per_source"],eligible=n,rate=n/config["paired_attempts_per_source"])
        indices = rng.integers(0,n,(config["bootstrap_repetitions"],n)) if n else None
        matrices[source] = {}
        for receiver in config["agents"]:
            rewards = np.asarray([r["outcomes"][receiver]["return_"] for r in selected],dtype=float)
            matrices[source][receiver] = estimate(rewards,indices,.05)
            if receiver == source:
                continue
            delta = np.asarray([r["outcomes"][receiver]["return_"]-r["outcomes"][source]["return_"] for r in selected],dtype=float)
            adjusted = estimate(delta,indices,.05/config["paired_primary_family"])
            pointwise = estimate(delta,indices,.05)
            subgroups: Dict[str, Any] = {}
            arrays = {}
            for context in ("low","normal","unclassified"):
                x = np.asarray([d for r,d in zip(selected,delta) if r["oxygen_context"]==context],dtype=float)
                arrays[context] = x
                subindices = rng.integers(0,len(x),(config["bootstrap_repetitions"],len(x))) if len(x) else None
                subgroups[context] = dict(estimate(x,subindices,.05),small_group=len(x)<20)
            interaction: Dict[str, Any] = dict(estimable=False,reason="A context has no eligible states")
            low,normal = arrays["low"],arrays["normal"]
            if len(low) and len(normal):
                il = rng.integers(0,len(low),(config["bootstrap_repetitions"],len(low)))
                ih = rng.integers(0,len(normal),(config["bootstrap_repetitions"],len(normal)))
                diff = low[il].mean(axis=1)-normal[ih].mean(axis=1)
                lo,hi = np.quantile(diff,[.025,.975])
                interaction = dict(estimable=True,mean=float(low.mean()-normal.mean()),ci_low=float(lo),ci_high=float(hi),
                    low_episodes=len(low),normal_episodes=len(normal),small_group=min(len(low),len(normal))<20)
            directions.append(dict(source=source,receiver=receiver,primary=adjusted,pointwise=pointwise,
                                   oxygen_subgroups=subgroups,low_minus_normal=interaction))
    if len(directions) != config["paired_primary_family"]:
        raise ValueError("Directional family size differs")
    return dict(directions=directions,return_matrix=matrices,eligibility=eligibility,
        family="Six directions; source-episode bootstrap, shared draws for each source's primary receiver contrasts; two-sided Bonferroni",
        oxygen_interpretation="Secondary pointwise 95% intervals; observational contexts; small-group warning below 20; not evidence oxygen caused death")


def analyze(source: Path, output: Path) -> None:
    meta = json.loads((source/"run.json").read_text())
    if meta["status"] != "complete":
        raise ValueError("Require complete final collection")
    portable = (source/"bundle.json").exists()
    if portable:
        for name,h in json.loads((source/"bundle.json").read_text())["files_sha256"].items():
            if file_hash(source/name) != h:
                raise ValueError("Portable artifact changed: "+name)
    for name,h in meta["output_sha256"].items():
        if portable and name.startswith(("shards/","controls/")) and not (source/name).exists():
            continue
        if file_hash(source/name) != h:
            raise ValueError("Raw artifact changed: "+name)
    config = meta["configuration"]
    report: Dict[str, Any] = dict(full_game=full_statistics(read_rows(source/"episodes.jsonl"),config),
                  paired=paired_statistics(read_rows(source/"paired.jsonl"),read_rows(source/"bank.jsonl"),config),
                  family_scope="Full-game and paired questions have separately declared error-control families; no pooled cross-family significance claim")
    output.mkdir(parents=True,exist_ok=True)
    for name in ("run.json","episodes.jsonl","bank.jsonl","paired.jsonl"):
        if (source/name).resolve() != (output/name).resolve():
            (output/name).write_bytes((source/name).read_bytes())
    write_json(output/"statistics.json",report)
    write_json(output/"bundle.json",dict(files_sha256={name:file_hash(output/name) for name in
        ("run.json","episodes.jsonl","bank.jsonl","paired.jsonl","statistics.json")},
        excluded="Large raw traces and durable snapshots stay local; portable reproduction does not replay the emulator"))
    print(json.dumps(dict(full_game_episodes=report["full_game"]["episodes"],
                         paired_eligibility=report["paired"]["eligibility"])),flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    analyze(args.source,args.output)


if __name__ == "__main__":
    main()
