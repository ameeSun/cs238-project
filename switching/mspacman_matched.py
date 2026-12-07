"""Prospective capability assessment and gated shared-control confirmation."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import time
from typing import Any, Dict, List

from .cli import revision, write_json
from .equivalence_analysis import equivalence_verdict
from .equivalence_study import utc
from .mspacman_pilot import collect, controls, estimate, jobs
from .policies import dependency_report
from .recovery_study import load_plan
from .study import file_hash
from .config import load_checkpoints


PROTOCOL = Path("docs/mspacman-matched-protocol.md")
CONFIG = Path("configs/mspacman-matched.json")


def validate_grid(rows: List[Dict[str, Any]], c: Dict[str, Any]) -> Dict[Any, Any]:
    import math
    expected = {(j["name"], j["seed"]): j for j in jobs(c)}
    found = {}
    for r in rows:
        key = (r["condition"], r["seeds"]["environment"])
        if key not in expected or key in found:
            raise ValueError("Unexpected or duplicate episode")
        j = expected[key]
        order = list(reversed(j["agents"])) if j["reverse"] else j["agents"]
        if (not r["done"] or not math.isfinite(r["return_"]) or r["game"] != c["game"]
                or r["epsilon"] != c["epsilon"] or r["controllers"] != order
                or r["reversed"] != j["reverse"] or r["interval"] != j["interval"]
                or r["seeds"] != dict(environment=j["seed"], exploration=j["seed"]+1000000, schedule=j["seed"]+2000000)):
            raise ValueError("Episode does not follow the fixed design")
        found[key] = r
    if set(found) != set(expected):
        raise ValueError("Incomplete fixed cohort")
    return found


def statistics(rows: List[Dict[str, Any]], c: Dict[str, Any], margin: float) -> Dict[str, Any]:
    import numpy as np
    found = validate_grid(rows, c)
    n = c["episodes_per_agent"]
    seeds = range(c["episode_seed_start"], c["episode_seed_start"]+n)
    indices = np.random.default_rng(c["bootstrap_seed"]).integers(0, n, (c["bootstrap_repetitions"], n))
    values, summaries = {}, {}
    for name in sorted({j["name"] for j in jobs(c)}):
        selected = [found[name, s] for s in seeds]
        x = np.asarray([r["return_"] for r in selected], dtype=float)
        values[name] = x
        decisions = sum(r["decisions"] for r in selected)
        summaries[name] = dict(estimate(x, indices), mean_decisions=decisions/n,
            reward_per_1000_decisions=float(x.sum())*1000/decisions,
            handoff_episodes=sum(r["handoffs"] > 0 for r in selected),
            frame_cap_episodes=sum(r["frames"] >= c["max_frames"] for r in selected),
            starts={a: sum(r["controllers"][0] == a for r in selected) for a in c["agents"]})
    delta = estimate(values["solo-seed0"]-values["solo-seed1"], indices)
    # A degenerate empirical interval alone is not accepted as equivalence evidence.
    verdict = equivalence_verdict(delta["ci_low"], delta["ci_high"], margin)
    if delta["constant"]:
        verdict = "inconclusive"
    contrasts = []
    if c["study_stage"] == "confirmation":
        for k in c["intervals"]:
            for a in c["agents"]:
                contrasts.append(dict(name=f"K{k}-minus-{a}", kind="switching_minus_solo", interval=k, baseline=a,
                    effect=estimate(values[f"periodic-seed0-seed1-K{k}"]-values["solo-"+a], indices, .05/5)))
        contrasts.append(dict(name="K1-minus-K100", kind="frequency",
            effect=estimate(values["periodic-seed0-seed1-K1"]-values["periodic-seed0-seed1-K100"], indices, .05/5)))
    return dict(study_stage=c["study_stage"], episodes=len(rows), seed_blocks=n, conditions=summaries,
        solo_gap_seed0_minus_seed1=delta, margin=margin, solo_gap_verdict=verdict,
        gate_passed=c["study_stage"] == "assessment" and verdict == "equivalent_within_margin",
        primary_contrasts=contrasts, family_size=len(contrasts), family_confidence=.95,
        bootstrap_repetitions=c["bootstrap_repetitions"], bootstrap_seed=c["bootstrap_seed"],
        limits="Equivalence concerns mean full-game return under this exact protocol; it does not imply equal statewise ability, identical behavior, or memorization. Bootstrap coverage is approximate.")


def check_artifacts(source: Path) -> Dict[str, Any]:
    meta = json.loads((source/"run.json").read_text())
    if meta["status"] != "complete":
        raise ValueError("Require complete cohort")
    portable = (source/"bundle.json").exists()
    if portable:
        for name, h in json.loads((source/"bundle.json").read_text())["files_sha256"].items():
            if file_hash(source/name) != h:
                raise ValueError("Portable artifact changed: "+name)
    for name, h in meta["output_sha256"].items():
        if portable and not (source/name).exists() and name != "episodes.jsonl":
            continue
        if file_hash(source/name) != h:
            raise ValueError("Raw artifact changed: "+name)
    return meta


def analyze(source: Path, output: Path) -> Dict[str, Any]:
    meta = check_artifacts(source)
    rows = [json.loads(l) for l in (source/"episodes.jsonl").read_text().splitlines()]
    result = statistics(rows, meta["configuration"], meta["equivalence_margin"])
    output.mkdir(parents=True, exist_ok=True)
    for name in ("run.json", "episodes.jsonl"):
        if (source/name).resolve() != (output/name).resolve():
            (output/name).write_bytes((source/name).read_bytes())
    write_json(output/"statistics.json", result)
    write_json(output/"bundle.json", dict(files_sha256={n: file_hash(output/n) for n in ("run.json", "episodes.jsonl", "statistics.json")},
        excluded="Raw per-decision traces remain local; numerical reproduction does not rerun ALE"))
    print(json.dumps(dict(stage=result["study_stage"], episodes=len(rows), solo_gap=result["solo_gap_seed0_minus_seed1"],
        gate_passed=result["gate_passed"], contrasts=result["primary_contrasts"])), flush=True)
    return result


def configurations() -> Dict[str, Any]:
    base = dict(game="MsPacman", manifest="configs/mspacman-checkpoints.json", candidate_agents=["seed0", "seed1", "seed2"],
        agents=["seed0", "seed1"], intervals=[1, 100], epsilon=.001, max_frames=108000, workers=2,
        control_attempts_per_agent=3, control_horizon=301, observation_stride=37, event_window=10,
        shard_seed_blocks=10, max_bytes_per_shard=2147483648, max_seconds=3600, bootstrap_repetitions=100000)
    return dict(reference_score=4000, equivalence_margin=400,
        assessment=dict(base, stage="calibration", study_stage="assessment", episodes_per_agent=300,
            episode_seed_start=242000, control_seed_start=239200, bootstrap_seed=20261208),
        confirmation=dict(base, stage="switching", study_stage="confirmation", episodes_per_agent=100,
            episode_seed_start=243000, control_seed_start=239300, bootstrap_seed=20261209))


def freeze(output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    config = json.loads(CONFIG.read_text())
    if config != configurations():
        raise ValueError("Configuration differs from the specified prospective study")
    files = list(Path("switching").glob("*.py"))+[CONFIG, PROTOCOL, Path("configs/mspacman-checkpoints.json"),
        Path("docs/mspacman-environment-probe.json"), Path("tests/test_mspacman_matched.py"),
        Path("scripts/audit-mspacman-pilot.py"), Path("data/mspacman-calibration/episodes.jsonl")]
    write_json(output, dict(created_utc=utc(), configuration=config, project=revision(),
        files_sha256={str(p): file_hash(p) for p in sorted(files)},
        registration="Both stages locally frozen before fresh assessment; pair selected after the earlier switching pilot"))


def gate(source: Path, plan_hash: str) -> Dict[str, str]:
    meta = check_artifacts(source)
    if (meta["plan_sha256"] != plan_hash or meta["configuration"] != configurations()["assessment"]
            or meta["equivalence_margin"] != 400):
        raise ValueError("Gate assessment belongs to another study")
    report = json.loads((source/"statistics.json").read_text())
    rows = [json.loads(l) for l in (source/"episodes.jsonl").read_text().splitlines()]
    if report != statistics(rows, meta["configuration"], meta["equivalence_margin"]):
        raise ValueError("Gate statistics do not reproduce")
    audit = json.loads((source/"trace-audit.json").read_text())
    if not audit["passed"] or audit["episodes"] != 600 or not report["gate_passed"]:
        raise ValueError("Capability gate did not pass a complete audited assessment")
    return {n: file_hash(source/n) for n in ("run.json", "statistics.json", "trace-audit.json", "episodes.jsonl")}


def execute(plan_path: Path, stage: str, output: Path, assessment: Path) -> None:
    plan = load_plan(plan_path)
    c = plan["configuration"][stage]
    plan_hash = file_hash(plan_path)
    gate_hashes = gate(assessment, plan_hash) if stage == "confirmation" else None
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    meta: Dict[str, Any] = dict(status="running", phase="controls", configuration=c, started_utc=utc(),
        dependencies=dependency_report(), project=revision(), plan_sha256=plan_hash,
        equivalence_margin=plan["configuration"]["equivalence_margin"], assessment_gate_hashes=gate_hashes,
        checkpoint_hashes={a: load_checkpoints(Path(c["manifest"]))[a].verify() for a in c["candidate_agents"]})
    write_json(output/"run.json", meta)
    try:
        valid = controls(c, output/"controls", started+c["max_seconds"], plan_hash)
        meta.update(validation=valid, environment=valid["environment"], phase="collection", completed_tasks=0, completed_episodes=0)
        write_json(output/"run.json", meta)
        complete = []
        with ProcessPoolExecutor(max_workers=c["workers"], mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(collect, c, b, min(b+c["shard_seed_blocks"], c["episodes_per_agent"]),
                str(output/"shards"/f"blocks-{b:04}"), started+c["max_seconds"], plan_hash)
                for b in range(0, c["episodes_per_agent"], c["shard_seed_blocks"])]
            for future in as_completed(futures):
                complete.append(future.result())
                meta.update(completed_tasks=len(complete), completed_episodes=sum(s["metadata"]["episodes"] for s in complete))
                write_json(output/"run.json", meta)
        with (output/"episodes.jsonl").open("x") as stream:
            for shard in sorted(complete, key=lambda s: s["metadata"]["begin"]):
                directory = Path(shard["directory"])
                for line in (directory/"episodes.jsonl").read_text().splitlines():
                    stream.write(json.dumps(dict(json.loads(line), shard=str(directory.relative_to(output))), sort_keys=True)+"\n")
        meta.update(status="complete", phase="complete", completed_utc=utc(), elapsed_seconds=time.monotonic()-started,
            output_sha256={str(p.relative_to(output)): file_hash(p) for p in output.rglob("*") if p.is_file() and p != output/"run.json"})
    except BaseException as error:
        meta.update(status="failed", error=str(error))
        raise
    finally:
        write_json(output/"run.json", meta)
    analyze(output, Path("data")/("mspacman-capability-"+stage))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("freeze")
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("execute")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--stage", choices=("assessment", "confirmation"), required=True)
    p.add_argument("--assessment", type=Path, default=Path("data/mspacman-capability-assessment"))
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("analyze")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    if a.command == "freeze":
        freeze(a.output)
    elif a.command == "execute":
        execute(a.plan, a.stage, a.output, a.assessment)
    else:
        analyze(a.source, a.output)


if __name__ == "__main__":
    main()
