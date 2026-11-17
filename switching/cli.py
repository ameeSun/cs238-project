"""Reproducible study commands; expensive/ROM-dependent imports stay lazy."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import analysis, checkpoints, upstream
from .config import Checkpoint, Experiment, load_checkpoints
from .policies import ALEEnvironment, TorchPolicy, dependency_report, load_upstream
from .diagnostics import DISTANCE, REPRESENTATION, shared_representation
from .runner import EvaluationRunner, JsonlSink
from .study import file_hash, load_frozen_plan
from .provenance import Panel


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def revision() -> Dict[str, Any]:
    return {"revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
            "diff_sha256": hashlib.sha256(subprocess.check_output(["git", "diff", "HEAD"])).hexdigest()}


def runtime(args: argparse.Namespace, exp: Experiment) -> Tuple[Any, Dict[str, Checkpoint], Dict[str, TorchPolicy], Dict[str, Any]]:
    entries = load_checkpoints(args.manifest)
    needed = {identity for condition in exp.conditions for identity in condition.agents}
    if not needed.issubset(entries):
        raise ValueError("Experiment references a checkpoint missing from its manifest")
    for identity in needed:
        if entries[identity].game != exp.game:
            raise ValueError("Checkpoint game does not match experiment")
        entries[identity].verify()
    original = load_upstream(args.upstream)
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    probe = ALEEnvironment(original, exp.game, exp.seeds[0].environment, exp.max_frames)
    try:
        metadata = probe.metadata()
        policies = {identity: TorchPolicy(original, entries[identity], probe.wrapped.action_space.n)
                    for identity in sorted(needed)}
    finally:
        probe.close()
    return original, entries, policies, metadata


def run(args: argparse.Namespace) -> None:
    exp = Experiment.load(args.config)
    plan = None
    if exp.split == "final":
        if args.plan is None or args.validation is None:
            raise ValueError("Final runs require --plan and --validation; run calibration and validation first")
        plan = load_frozen_plan(args.plan, exp, load_checkpoints(args.manifest), args.manifest, args.validation)
    original, entries, policies, environment = runtime(args, exp)
    if exp.split == "final":
        validated = json.loads(args.validation.read_text())
        if validated["environment"] != environment:
            raise ValueError("Current ROM/action mapping/environment differs from validation")
        if not dependency_report()["compatible"]:
            raise ValueError("Current dependencies differ from the original evaluation environment")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest: Dict[str, Any] = {"status": "running", "configuration": asdict(exp), "configuration_sha256": exp.digest(),
                "checkpoint_manifest_sha256": file_hash(args.manifest),
                "checkpoint_hashes": {key: entries[key].sha256 for key in policies},
                "environment": environment, "dependencies": dependency_report(),
                "project": revision(), "host": platform.platform(),
                "upstream_source_hashes": upstream.verify(args.upstream),
                "snapshot_restore_method": ALEEnvironment.snapshot_method,
                "plan": plan, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if plan:
        manifest["study_plan_sha256"] = file_hash(args.plan)
    checkpoint_set = hashlib.sha256(json.dumps(manifest["checkpoint_hashes"], sort_keys=True).encode()).hexdigest()
    environment_hash = hashlib.sha256(json.dumps(environment, sort_keys=True).encode()).hexdigest()
    manifest.update(checkpoint_set_sha256=checkpoint_set, environment_sha256=environment_hash)
    write_json(args.output / "run.json", manifest)
    sink = JsonlSink(args.output / "records.jsonl",
                     max_bytes=int(plan["storage_budget_bytes"]) if plan else args.max_bytes,
                     metadata={"checkpoint_set_sha256": checkpoint_set,
                               "environment_sha256": environment_hash, "representation": REPRESENTATION,
                               "checkpoint_hashes": manifest["checkpoint_hashes"]})
    start = time.monotonic()
    seconds = float(plan["runtime_budget_seconds"]) if plan else args.max_seconds
    factory = lambda seed: ALEEnvironment(original, exp.game, seed, exp.max_frames)
    runner = EvaluationRunner(factory, policies, sink, shared_representation, start + seconds)
    try:
        summaries = runner.run(exp)
        elapsed = time.monotonic() - start
        full_decisions = sum(row.get("decisions", 0) for row in summaries)
        manifest.update(status="complete", elapsed_seconds=elapsed,
                        full_episode_decisions=full_decisions,
                        full_episode_decisions_per_second=full_decisions / elapsed,
                        results=len(summaries))
    except BaseException as error:
        manifest.update(status="failed", error=str(error), elapsed_seconds=time.monotonic() - start)
        raise
    finally:
        sink.close()
        manifest["records_sha256"] = file_hash(args.output / "records.jsonl")
        write_json(args.output / "run.json", manifest)
    print(json.dumps({"output": str(args.output), "elapsed_seconds": manifest["elapsed_seconds"],
                      "full_episode_decisions_per_second": manifest["full_episode_decisions_per_second"]}, indent=2))


def verified_records(paths: Sequence[Path]) -> List[Dict[str, Any]]:
    for path in paths:
        manifest = json.loads((path.parent / "run.json").read_text())
        if manifest["status"] != "complete" or manifest["records_sha256"] != file_hash(path):
            raise ValueError(f"Incomplete or modified run: {path}")
    return analysis.read_records(paths, kinds={"episode", "paired", "eligibility", "observation"})


def validate(args: argparse.Namespace) -> None:
    from .validation import verify
    entries = load_checkpoints(args.manifest)
    identities = sorted(name for name, entry in entries.items() if entry.game == args.game)
    if not identities:
        raise ValueError("Manifest contains no checkpoints for the selected game")
    exp = Experiment.from_dict({"game": args.game, "split": "pilot",
        "seeds": [{"environment": args.seed, "exploration": args.seed + 1, "schedule": args.seed + 2}],
        "conditions": [{"name": name, "kind": "solo", "agents": [name]} for name in identities]})
    original, entries, policies, metadata = runtime(args, exp)
    args.output.mkdir(parents=True, exist_ok=False)
    sink = JsonlSink(args.output / "validation-traces.jsonl")
    try:
        report = verify(lambda seed: ALEEnvironment(original, exp.game, seed), policies, sink,
                        args.game, exp.seeds[0])
        report.update(dependencies=dependency_report(), environment=metadata,
                      snapshot_restore_method=ALEEnvironment.snapshot_method,
                      checkpoint_hashes={name: entries[name].sha256 for name in policies},
                      upstream_source_hashes=upstream.verify(args.upstream), project=revision())
    except BaseException as error:
        write_json(args.output / "validation.json", {"passed": False, "error": str(error)})
        raise
    finally:
        sink.close()
    write_json(args.output / "validation.json", report)
    print(json.dumps({"passed": True, "output": str(args.output)}, indent=2))


def select(args: argparse.Namespace) -> None:
    rule = json.loads(args.rule.read_text())
    entries = load_checkpoints(args.manifest)
    selected_candidates = {name: entries[name] for name in rule["candidates"]}
    result = analysis.select_checkpoints(verified_records(args.records), selected_candidates,
        reference=rule["reference_score"], matching_fraction=rule["matching_fraction"],
        minimum_score=rule["minimum_score"], minimum_episodes=rule["minimum_episodes"],
        epsilon=rule["epsilon"])
    result.update(checkpoint_manifest_sha256=file_hash(args.manifest),
                  selection_rule_sha256=file_hash(args.rule),
                  calibration_inputs={str(path): file_hash(path) for path in args.records})
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


def freeze(args: argparse.Namespace) -> None:
    selection = json.loads(args.selection.read_text())
    if selection["checkpoint_manifest_sha256"] != file_hash(args.manifest):
        raise ValueError("Manifest changed since checkpoint selection")
    if not selection["selected_agents"]:
        raise ValueError("No suitable pair exists; report selection failure")
    entries = load_checkpoints(args.manifest)
    plan = {"scope": args.scope, "game": entries[selection["selected_agents"][0]].game, "selection": selection,
            "experiment_sha256": [Experiment.load(path).digest() for path in args.configs],
            "checkpoint_manifest_sha256": file_hash(args.manifest),
            "validation_sha256": file_hash(args.validation),
            "identical_policy_aliases": {name: entry.copy_of for name, entry in entries.items()
                                         if entry.copy_of in selection["selected_agents"]},
            "practical_loss": args.practical_loss, "runtime_budget_seconds": args.max_seconds,
            "storage_budget_bytes": args.max_bytes, "target_ci_half_width": args.target_ci,
            "branch_randomness": "restore-common-starting-rng", "interval_scope": "pointwise-descriptive",
            "diagnostics": {"representation": REPRESENTATION, "distance": DISTANCE},
            "video_selection": "largest-negative-and-largest-positive-delta-per-direction; lexicographic-episode-ties"}
    if args.scope == "full-game-switching":
        if args.pilot_run is None or args.analysis_settings is None:
            raise ValueError("Full-game freezing requires --pilot-run and --analysis-settings")
        from .frequency import audit_run, frequency_statistics
        pilot, episodes = audit_run(args.pilot_run)
        pilot_exp = Experiment.from_dict(pilot["configuration"])
        settings = json.loads(args.analysis_settings.read_text())
        frequency_statistics(episodes, pilot_exp, settings)
        validated = json.loads(args.validation.read_text())
        if (pilot_exp.split != "pilot" or pilot["fullgame_audit"]["exact_copy_episodes"] < 4
                or pilot["checkpoint_manifest_sha256"] != file_hash(args.manifest)
                or pilot["environment"] != validated["environment"]
                or pilot["upstream_source_hashes"] != validated["upstream_source_hashes"]
                or not pilot["dependencies"]["compatible"]
                or pilot["dependencies"]["installed"] != validated["dependencies"]["installed"]
                or pilot["checkpoint_hashes"] != {name: entries[name].sha256 for name in pilot["checkpoint_hashes"]}
                or set(settings["agents"]) != set(selection["selected_agents"])):
            raise ValueError("Pilot must pass original-environment, checkpoint, and exact-copy checks")
        plan.update(pilot_audit=pilot["fullgame_audit"], pilot_records_sha256=pilot["records_sha256"],
                    pilot_environment_seeds=[s.environment for s in pilot_exp.seeds],
                    frequency_analysis_path=str(args.analysis_settings), frequency_analysis_sha256=file_hash(args.analysis_settings),
                    frequency_analysis=settings, pilot_elapsed_seconds=pilot["elapsed_seconds"],
                    pilot_decisions=sum(row["decisions"] for row in episodes))
        if args.matching_report:
            report = json.loads(args.matching_report.read_text())
            plan.update(score_matching_report=report, score_matching_report_sha256=file_hash(args.matching_report))
    elif args.analysis_settings is not None:
        plan.update(paired_analysis_path=str(args.analysis_settings), paired_analysis_sha256=file_hash(args.analysis_settings),
                    paired_analysis=json.loads(args.analysis_settings.read_text()))
    from .study import validate_plan
    for path in args.configs:
        config = Experiment.load(path)
        if config.split != "final":
            raise ValueError("Freeze only final evaluation configurations")
        validate_plan(plan, config, entries, json.loads(args.validation.read_text()))
    if args.output.exists():
        raise FileExistsError("Choose a new plan path rather than overwriting a frozen plan")
    write_json(args.output, plan)


def grid(args: argparse.Namespace) -> None:
    from itertools import combinations
    entries = load_checkpoints(args.manifest)
    names = sorted(name for name, entry in entries.items() if entry.game == args.game and not entry.copy_of)
    if args.selection:
        names = json.loads(args.selection.read_text())["selected_agents"]
    conditions: List[Dict[str, Any]] = [{"name": name, "kind": "solo", "agents": [name]} for name in names]
    if args.split == "final":
        if not args.selection:
            raise ValueError("Final grid requires checkpoint selection")
        for name in names:
            copies = [key for key, entry in entries.items() if entry.copy_of == name]
            if not copies:
                raise ValueError(f"Provide an identical_policy_aliases manifest entry for {name}")
            conditions.append({"name": f"self-{name}", "kind": "single", "agents": [name, copies[0]], "interval": 1000})
        for a, b in combinations(names, 2):
            for source, target in ((a, b), (b, a)):
                conditions.append({"name": f"paired-{source}-{target}", "kind": "paired", "agents": [source, target]})
            conditions.append({"name": f"single-{a}-{b}", "kind": "single", "agents": [a, b],
                               "interval": 1000, "balanced": True})
            for interval in (1, 10, 100, 1000):
                for kind in ("periodic", "random"):
                    conditions.append({"name": f"{kind}-{interval}-{a}-{b}", "kind": kind,
                                       "agents": [a, b], "interval": interval, "balanced": True})
    payload = {"game": args.game, "split": args.split, "epsilon": args.epsilon,
               "tau": 1000, "horizon": 1000, "observation_stride": 100,
               "conditions": conditions,
               "seeds": [{"environment": n, "exploration": n + 1000000, "schedule": n + 2000000}
                         for n in range(args.seed_start, args.seed_start + args.episodes)]}
    experiment = Experiment.from_dict(payload)
    write_json(args.output, asdict(experiment))
    print(json.dumps({"conditions": len(conditions), "source_episodes": sum(2 if c.balanced else 1 for c in experiment.conditions) * len(experiment.seeds),
                      "configuration_sha256": experiment.digest()}, indent=2))


def analyze(args: argparse.Namespace) -> None:
    records = verified_records(args.records)
    rows = analysis.summarize(records, args.bootstrap_seed, args.repetitions, args.alpha)
    plans = {}
    for path in args.records:
        manifest = json.loads((path.parent / "run.json").read_text())
        if manifest.get("plan"):
            plans[Panel.from_run_manifest(manifest)] = manifest["plan"]
    for row in rows:
        if row["metric"] == "delta" and Panel.from_record(row) in plans:
            loss = plans[Panel.from_record(row)]["practical_loss"]
            row["practical_loss"] = loss
            thresholds = [("zero", 0)]
            if loss is not None:
                thresholds.append(("negative_practical_loss", -loss))
            for label, threshold in thresholds:
                location = "unavailable"
                if row["ci_low"] is not None:
                    location = "below" if row["ci_high"] < threshold else "above" if row["ci_low"] > threshold else "overlaps"
                row["interval_vs_" + label] = location
    analysis.write_tables(rows, args.output)
    write_json(args.output / "diagnostics.json", analysis.diagnostics(records))
    from .videos import examples
    write_json(args.output / "examples.json", examples(records))
    if args.references:
        normalized = analysis.normalize(rows, json.loads(args.references.read_text()))
        write_json(args.output / "normalized.json", normalized)
    if args.plots:
        from .figures import plot
        plot(rows, args.output)
    write_json(args.output / "analysis.json", {"input_hashes": {str(path): file_hash(path) for path in args.records},
               "bootstrap_seed": args.bootstrap_seed, "repetitions": args.repetitions, "alpha": args.alpha,
               "inference": "pointwise descriptive confidence intervals; no confirmatory multiplicity adjustment"})


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Report original dependency compatibility and ROM availability")
    doctor.add_argument("--output", type=Path)
    fetch = commands.add_parser("fetch-upstream", help="Fetch pinned original inference sources")
    fetch.add_argument("--output", type=Path, default=Path("third_party/atari-agents"))
    archive = commands.add_parser("checkpoint", help="List or fetch individual remote-tar checkpoint members")
    archive.add_argument("url")
    archive.add_argument("--member")
    archive.add_argument("--output", type=Path)
    archive.add_argument("--max-bytes", type=int, default=32 * 1024 * 1024)
    for name in ("run", "validate"):
        command = commands.add_parser(name)
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--upstream", type=Path, default=Path("third_party/atari-agents"))
        command.add_argument("--output", type=Path, required=True)
        if name == "run":
            command.add_argument("--config", type=Path, required=True)
            command.add_argument("--plan", type=Path)
            command.add_argument("--validation", type=Path)
            command.add_argument("--max-seconds", type=float, default=600)
            command.add_argument("--max-bytes", type=int, default=256 * 1024 * 1024)
        else:
            command.add_argument("--game", default="Breakout")
            command.add_argument("--seed", type=int, default=123)
    selection = commands.add_parser("select")
    selection.add_argument("--manifest", type=Path, required=True)
    selection.add_argument("--records", type=Path, nargs="+", required=True)
    selection.add_argument("--rule", type=Path, required=True)
    selection.add_argument("--output", type=Path, required=True)
    frozen = commands.add_parser("freeze")
    frozen.add_argument("--scope", choices=("score-matched", "directional-handoff", "full-game-switching"), default="score-matched")
    frozen.add_argument("--pilot-run", type=Path)
    frozen.add_argument("--analysis-settings", type=Path)
    frozen.add_argument("--matching-report", type=Path)
    frozen.add_argument("--manifest", type=Path, required=True)
    frozen.add_argument("--selection", type=Path, required=True)
    frozen.add_argument("--validation", type=Path, required=True)
    frozen.add_argument("--configs", type=Path, nargs="+", required=True)
    frozen.add_argument("--practical-loss", type=float)
    frozen.add_argument("--target-ci", type=float)
    frozen.add_argument("--max-seconds", type=float, required=True)
    frozen.add_argument("--max-bytes", type=int, required=True)
    frozen.add_argument("--output", type=Path, required=True)
    generated = commands.add_parser("grid")
    generated.add_argument("--manifest", type=Path, required=True)
    generated.add_argument("--selection", type=Path)
    generated.add_argument("--game", default="Breakout")
    generated.add_argument("--split", choices=("pilot", "calibration", "final"), required=True)
    generated.add_argument("--seed-start", type=int, required=True)
    generated.add_argument("--episodes", type=int, required=True)
    generated.add_argument("--epsilon", type=float, default=0.001)
    generated.add_argument("--output", type=Path, required=True)
    analyzed = commands.add_parser("analyze")
    analyzed.add_argument("--records", type=Path, nargs="+", required=True)
    analyzed.add_argument("--output", type=Path, required=True)
    analyzed.add_argument("--bootstrap-seed", type=int, default=2026)
    analyzed.add_argument("--repetitions", type=int, default=2000)
    analyzed.add_argument("--alpha", type=float, default=0.05)
    analyzed.add_argument("--references", type=Path)
    analyzed.add_argument("--plots", action="store_true")
    video = commands.add_parser("video")
    video.add_argument("--run", type=Path, required=True)
    video.add_argument("--episode", required=True)
    video.add_argument("--branch", choices=("continue", "handoff"), default="handoff")
    video.add_argument("--upstream", type=Path, default=Path("third_party/atari-agents"))
    video.add_argument("--output", type=Path, required=True)
    directional = commands.add_parser("analyze-directional")
    directional.add_argument("--preregistration", type=Path, required=True)
    directional.add_argument("--main-run", type=Path, required=True)
    directional.add_argument("--control-run", type=Path, required=True)
    directional.add_argument("--output", type=Path, required=True)
    directional.add_argument("--plots", action="store_true")
    reproduced = commands.add_parser("reproduce-directional")
    reproduced.add_argument("--bundle", type=Path, required=True)
    states = commands.add_parser("analyze-handoff-states")
    for name, default in (("directional-run", "results/breakout-directional-v2"),
                          ("directional-config", "configs/breakout-directional-v2.json"),
                          ("directional-plan", "configs/breakout-directional-plan-v2.json"),
                          ("calibration-run", "results/breakout-calibration"),
                          ("manifest", "configs/checkpoints.json"),
                          ("validation", "docs/breakout-validation-replay.json"),
                          ("upstream", "third_party/atari-agents"),
                          ("settings", "configs/breakout-state-analysis.json")):
        states.add_argument("--" + name, type=Path, default=Path(default))
    states.add_argument("--output", type=Path, required=True)
    states.add_argument("--max-seconds", type=float, default=1800)
    state_reproduced = commands.add_parser("reproduce-handoff-states")
    state_reproduced.add_argument("--bundle", type=Path, required=True)
    from .frequency_cli import configure
    configure(commands)
    from .launch_cli import configure as configure_launch
    configure_launch(commands)
    return root


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parser().parse_args(argv)
    try:
        if args.command == "doctor":
            report = dependency_report()
            try:
                from ale_py import roms
                report["breakout_rom"] = str(roms.Breakout)
            except (ImportError, AttributeError):
                report["breakout_rom"] = None
            report["host"] = platform.platform()
            if args.output:
                write_json(args.output, report)
            print(json.dumps(report, indent=2))
        elif args.command == "fetch-upstream":
            print(json.dumps(upstream.fetch(args.output), indent=2))
        elif args.command == "checkpoint":
            if args.member:
                if args.output is None:
                    raise ValueError("--member requires --output")
                print(json.dumps(checkpoints.retrieve(args.url, args.member, args.output, args.max_bytes), indent=2))
            else:
                print(json.dumps(checkpoints.inspect_archive(args.url, min(args.max_bytes, 1024 * 1024)), indent=2))
        elif args.command == "video":
            from .videos import replay_video
            replay_video(args.run, args.episode, args.branch, args.upstream, args.output)
        elif args.command == "analyze-directional":
            from .directional import analyze_files
            result = analyze_files(args.preregistration, args.main_run, args.control_run, args.output, args.plots)
            print(json.dumps({"output": str(args.output), "aggregate": result["aggregate"],
                              "directions": result["directions"]}, indent=2))
        elif args.command == "reproduce-directional":
            from .directional import reproduce_summary
            print(json.dumps(reproduce_summary(args.bundle), indent=2))
        elif args.command == "analyze-handoff-states":
            from .state_analysis import run_analysis
            run_analysis(args)
        elif args.command == "reproduce-handoff-states":
            from .state_analysis import reproduce_summary as reproduce_states
            print(json.dumps(reproduce_states(args.bundle), indent=2))
        elif args.command.startswith("launch-"):
            from .launch_cli import execute as execute_launch
            execute_launch(args)
        elif args.command in {"frequency-grid", "analyze-frequency", "match-scores", "analyze-matched", "reproduce-frequency"}:
            from .frequency_cli import execute
            execute(args)
        else:
            {"run": run, "validate": validate, "select": select, "freeze": freeze,
             "grid": grid, "analyze": analyze}[args.command](args)
    except (ValueError, OSError, RuntimeError, KeyError, ImportError) as error:
        raise SystemExit(f"{args.command}: {error}") from error
