"""Command surfaces for the independently frozen launch-state study."""

import argparse
import json
from pathlib import Path
from typing import Any

from .config import Experiment
from .study import file_hash


def configure(commands: Any) -> None:
    for name in ("launch-validate", "launch-freeze", "launch-collect", "launch-evaluate", "launch-analyze", "launch-study"):
        parser = commands.add_parser(name)
        parser.add_argument("--manifest", type=Path, default=Path("configs/checkpoints.json"))
        parser.add_argument("--validation", type=Path, default=Path("docs/breakout-validation-replay.json"))
        parser.add_argument("--upstream", type=Path, default=Path("third_party/atari-agents"))
        parser.add_argument("--output", type=Path, required=True)
        if name == "launch-freeze":
            parser.add_argument("--config", type=Path, required=True)
            parser.add_argument("--detector-validation", type=Path, required=True)
            parser.add_argument("--pilot-run", type=Path)
            parser.add_argument("--pilot-evidence", type=Path, default=Path("docs/breakout-launch-pilot-validation.json"))
        elif name in {"launch-collect", "launch-evaluate", "launch-analyze", "launch-study"}:
            parser.add_argument("--plan", type=Path, required=True)
        if name == "launch-evaluate":
            parser.add_argument("--bank", type=Path, required=True)
        if name == "launch-analyze":
            parser.add_argument("--run", type=Path, required=True)
    reproduced = commands.add_parser("launch-reproduce")
    reproduced.add_argument("--bundle", type=Path, required=True)


def freeze(args: argparse.Namespace) -> None:
    from .cli import write_json
    if args.output.exists():
        raise FileExistsError("Choose a new frozen plan path")
    config = json.loads(args.config.read_text())
    exp = Experiment.from_dict(config["experiment"])
    detector = json.loads(args.detector_validation.read_text())
    validation = json.loads(args.validation.read_text())
    if (not detector["passed"] or detector["environment"] != validation["environment"]
            or not detector["dependencies"]["compatible"]
            or exp.game != "Breakout" or exp.epsilon != .001 or exp.tau != 1000 or exp.horizon != 1000
            or exp.observation_stride != 0 or len(exp.conditions) != 2
            or {c.agents for c in exp.conditions if c.kind == "paired"} != {("seed0", "seed2"), ("seed2", "seed0")}
            or (config["recent_window"], config["waiting_window"], config["motion_window"], config["launch_max_decisions"]) != (10, 30, 8, 8)):
        raise ValueError("Study or detector differs from the validated fixed protocol")
    files = [args.config, args.manifest, args.validation, args.detector_validation]
    if exp.split == "final":
        if args.pilot_run is None or len(exp.seeds) != 100 or any(s.environment < 50000 for s in exp.seeds):
            raise ValueError("Final plan requires 100 fresh seeds per source and an independent pilot")
        pilot = json.loads((args.pilot_run / "run.json").read_text())
        if pilot["status"] != "complete" or not pilot["copy_controls_passed"] or not pilot["copy_controls"]:
            raise ValueError("Launch pilot must complete and pass identical-copy trajectory controls")
        if file_hash(args.pilot_run / "records.jsonl") != pilot["records_sha256"]:
            raise ValueError("Pilot records changed")
        if file_hash(args.pilot_evidence) != file_hash(args.pilot_run / "run.json"):
            raise ValueError("Portable pilot evidence differs from audited pilot")
        files.append(args.pilot_evidence)
    elif exp.split != "pilot":
        raise ValueError("Launch study supports pilot or final cohorts")
    write_json(args.output, dict(config_path=str(args.config), files_sha256={str(p): file_hash(p) for p in files},
        manifest_sha256=file_hash(args.manifest), validation_sha256=file_hash(args.validation),
        detector_validation_sha256=file_hash(args.detector_validation),
        family_size=10, analysis=config["analysis"],
        question="Do category-specific handoff effects and common-launch attenuation replicate on fresh source episodes?",
        score_equivalence_asserted=False, selection="all fixed source episodes at tau; entire bank saved before outcomes"))


def execute(args: argparse.Namespace) -> None:
    if args.command == "launch-reproduce":
        from .launch_analysis import reproduce_bundle
        print(json.dumps(reproduce_bundle(args.bundle), indent=2))
    elif args.command == "launch-study":
        from .cli import write_json
        from .launch_study import collect_bank, evaluate_bank
        from .launch_analysis import analyze_files
        args.output.mkdir(parents=True, exist_ok=False)
        root = args.output
        state = dict(status="running", phase="state_bank", plan_sha256=file_hash(args.plan))
        write_json(root / "run.json", state)
        task = argparse.Namespace(**vars(args))
        try:
            task.output = root / "bank"
            collect_bank(task)
            state["phase"] = "continuations"
            write_json(root / "run.json", state)
            task.bank, task.output = root / "bank", root / "evaluation"
            evaluate_bank(task)
            state["phase"] = "analysis"
            write_json(root / "run.json", state)
            task.run, task.output = root / "evaluation", root / "analysis"
            analyze_files(task)
            state.update(status="complete", phase="complete")
        except BaseException as error:
            state.update(status="failed", error=str(error))
            raise
        finally:
            write_json(root / "run.json", state)
    elif args.command == "launch-freeze":
        freeze(args)
    elif args.command == "launch-analyze":
        from .launch_analysis import analyze_files
        analyze_files(args)
    elif args.command == "launch-validate":
        from .launch_study import validate_detector
        validate_detector(args)
    elif args.command == "launch-collect":
        from .launch_study import collect_bank
        collect_bank(args)
    else:
        from .launch_study import evaluate_bank
        evaluate_bank(args)
