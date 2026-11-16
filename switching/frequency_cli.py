"""CLI workflows for the staged full-game experiment."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

from . import analysis
from .config import Experiment, load_checkpoints
from .frequency import audit_run, frequency_statistics, make_grid, score_matching
from .study import file_hash, load_frozen_plan


def configure(commands: Any) -> None:
    grid = commands.add_parser("frequency-grid")
    grid.add_argument("--manifest", type=Path, required=True)
    grid.add_argument("--agents", nargs=2, required=True)
    grid.add_argument("--split", choices=("pilot", "final"), required=True)
    grid.add_argument("--seed-start", type=int, required=True)
    grid.add_argument("--episodes", type=int, required=True)
    grid.add_argument("--include-random", action="store_true")
    grid.add_argument("--output", type=Path, required=True)
    analyzed = commands.add_parser("analyze-frequency")
    analyzed.add_argument("--run", type=Path, required=True)
    analyzed.add_argument("--config", type=Path, required=True)
    analyzed.add_argument("--settings", type=Path, required=True)
    analyzed.add_argument("--plan", type=Path)
    analyzed.add_argument("--manifest", type=Path, default=Path("configs/checkpoints.json"))
    analyzed.add_argument("--validation", type=Path, default=Path("docs/breakout-validation-replay.json"))
    analyzed.add_argument("--output", type=Path, required=True)
    analyzed.add_argument("--plots", action="store_true")
    matched = commands.add_parser("match-scores")
    matched.add_argument("--run", type=Path, required=True)
    matched.add_argument("--config", type=Path, required=True)
    matched.add_argument("--rule", type=Path, required=True)
    matched.add_argument("--manifest", type=Path, required=True)
    matched.add_argument("--validation", type=Path, default=Path("docs/breakout-validation-replay.json"))
    matched.add_argument("--output", type=Path, required=True)
    paired = commands.add_parser("analyze-matched")
    for name in ("run", "config", "plan", "manifest", "validation", "output"):
        paired.add_argument("--" + name, type=Path, required=True)
    paired.add_argument("--plots", action="store_true")
    reproduced = commands.add_parser("reproduce-frequency")
    reproduced.add_argument("--bundle", type=Path, required=True)


def execute(args: argparse.Namespace) -> None:
    from .cli import write_json
    if args.command == "reproduce-frequency":
        bundle = json.loads((args.bundle / "bundle.json").read_text())
        if set(bundle["files_sha256"]) != {"frequency-report.json", "run.json", "episodes.jsonl", "analysis-settings.json"}:
            raise ValueError("Incomplete summary bundle")
        for name, expected in bundle["files_sha256"].items():
            if Path(name).name != name or file_hash(args.bundle / name) != expected:
                raise ValueError("Summary bundle changed or contains a nonlocal path")
        settings = json.loads((args.bundle / "analysis-settings.json").read_text())
        manifest = json.loads((args.bundle / "run.json").read_text())
        result = frequency_statistics(analysis.read_records([args.bundle / "episodes.jsonl"]),
                                     Experiment.from_dict(manifest["configuration"]), settings)
        saved = json.loads((args.bundle / "frequency-report.json").read_text())
        if any(saved[key] != value for key, value in result.items()):
            raise ValueError("Recomputed statistics differ from saved report")
        print(json.dumps({"numerical_reproduction": "passed", "family_size": result["family_size"],
                          "caveat": "summary reproduction does not repeat original trace audits"}))
        return
    if args.output.exists():
        raise FileExistsError("Choose a new output path")
    if args.command == "frequency-grid":
        entries = load_checkpoints(args.manifest)
        originals = [entries[name] for name in args.agents]
        if (len({e.game for e in originals}) != 1 or len({e.training_seed for e in originals}) != 2
                or any(e.copy_of or e.algorithm != "DQN" or e.protocol != "modern" for e in originals)):
            raise ValueError("Choose independent modern DQN training runs from one game")
        copies = {}
        for name in args.agents:
            aliases = [key for key, e in entries.items() if e.copy_of == name]
            if not aliases and args.split == "pilot":
                raise ValueError(f"Pilot requires an identical-policy alias for {name}")
            if aliases:
                copies[name] = aliases[0]
        exp = make_grid(originals[0].game, args.agents, copies, args.split, args.seed_start, args.episodes, args.include_random)
        write_json(args.output, asdict(exp))
        print(json.dumps({"output": str(args.output), "episodes": sum(2 if c.balanced else 1 for c in exp.conditions) * len(exp.seeds)}))
        return
    if args.command == "analyze-matched":
        from .directional import directional_statistics, read_audited_paired_run
        exp = Experiment.load(args.config)
        plan = load_frozen_plan(args.plan, exp, load_checkpoints(args.manifest), args.manifest, args.validation)
        selection = plan["selection"]
        if not selection.get("equivalence_established") or not -selection["margin"] < selection["ci_low"] <= selection["ci_high"] < selection["margin"]:
            raise ValueError("Matched incompatibility analysis requires established solo-score equivalence")
        manifest, records, _ = read_audited_paired_run(args.run, args.config, args.plan, args.manifest, args.validation, False)
        selected_ids = set(selection["selected_agents"])
        main = [r for r in records if r["target"] in selected_ids]
        controls = [r for r in records if r["target"] not in selected_ids]
        result = directional_statistics(main, controls, plan["paired_analysis"])
        result.update(input_records_sha256=manifest["records_sha256"],
                      plan_sha256=file_hash(args.plan), matching_evidence=selection,
                      limitation="mean solo-score equivalence does not establish equal skill in every state")
        result["aggregate"]["role"] = "secondary descriptive summary"
        result["provenance"] = dict(analysis_settings_sha256=plan["paired_analysis_sha256"],
                                    records_sha256=manifest["records_sha256"], plan_sha256=file_hash(args.plan))
        write_json(args.output / "directional-report.json", result)
        analysis.write_tables(result["directions"], args.output)
        for name, rows in (("main-summaries.jsonl", main), ("control-summaries.jsonl", controls)):
            (args.output / name).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
        # Preserve byte identity with the frozen settings hash, including its formatting.
        (args.output / "analysis-settings.json").write_text(Path(plan["paired_analysis_path"]).read_text())
        names = ("directional-report.json", "main-summaries.jsonl", "control-summaries.jsonl", "analysis-settings.json")
        write_json(args.output / "bundle.json", {"files_sha256": {name: file_hash(args.output / name) for name in names}})
        if args.plots:
            from .figures import plot
            plot_rows = []
            for effect in result["directions"]:
                template = next(r for r in main if r["type"] == "paired" and
                                (r["source"], r["target"]) == (effect["source"], effect["target"]))
                plot_rows.append(dict(template, metric="delta", mean=effect["mean_delta"],
                    ci_low=effect["family_ci_low"], ci_high=effect["family_ci_high"],
                    interval_label="Bonferroni intervals: two directions, family confidence 95%"))
            plot(plot_rows, args.output)
        print(json.dumps({"output": str(args.output), "directions": result["directions"]}, indent=2))
        return
    exp = Experiment.load(args.config)
    manifest, rows = audit_run(args.run)
    if manifest["configuration_sha256"] != exp.digest() or manifest["checkpoint_manifest_sha256"] != file_hash(args.manifest):
        raise ValueError("Run does not match supplied configuration/checkpoint manifest")
    entries = load_checkpoints(args.manifest)
    needed = {a for c in exp.conditions for a in c.agents}
    expected_hashes = {a: entries[a].sha256 for a in needed}
    if manifest["checkpoint_hashes"] != expected_hashes:
        raise ValueError("Run checkpoint identities differ from the frozen inputs")
    validation = json.loads(args.validation.read_text())
    if (not validation.get("passed") or manifest["environment"] != validation["environment"]
            or manifest["upstream_source_hashes"] != validation["upstream_source_hashes"]
            or not manifest["dependencies"]["compatible"]
            or any(manifest["dependencies"][key] != validation["dependencies"][key] for key in ("installed", "python"))):
        raise ValueError("Run environment or dependencies differ from validation")
    if args.command == "match-scores":
        rule = json.loads(args.rule.read_text())
        candidates = [entries[name] for name in rule["agents"]]
        if (len(candidates) != 2 or len({e.training_seed for e in candidates}) != 2
                or len({e.game for e in candidates}) != 1
                or any(e.copy_of or e.algorithm != "DQN" or e.protocol != "modern" for e in candidates)):
            raise ValueError("Match distinct modern DQN training runs from one game")
        if rule["checkpoint_manifest_sha256"] != file_hash(args.manifest):
            raise ValueError("Matching checkpoint manifest differs from rule")
        if rule["validation_sha256"] != file_hash(args.validation):
            raise ValueError("Matching environment validation differs from rule")
        result = score_matching(rows, exp, rule, expected_hashes)
        result.update(rule_sha256=file_hash(args.rule), checkpoint_manifest_sha256=file_hash(args.manifest),
                      records_sha256=manifest["records_sha256"])
        write_json(args.output, result)
    else:
        if exp.split == "final":
            if args.plan is None:
                raise ValueError("Final analysis requires its frozen plan")
            plan = load_frozen_plan(args.plan, exp, entries, args.manifest, args.validation)
            if (manifest["study_plan_sha256"] != file_hash(args.plan) or manifest["plan"] != plan
                    or plan["frequency_analysis_sha256"] != file_hash(args.settings)):
                raise ValueError("Final run or analysis settings differ from frozen plan")
        settings = json.loads(args.settings.read_text())
        result = frequency_statistics(rows, exp, settings)
        result.update(audit=manifest["fullgame_audit"], input_records_sha256=manifest["records_sha256"],
                      settings_sha256=file_hash(args.settings), configuration_sha256=exp.digest(),
                      inference_role="pilot diagnostics only" if exp.split == "pilot" else "predeclared final comparisons")
        if exp.split == "final":
            result.update(matching_evidence=plan.get("score_matching_report"), practical_loss=plan["practical_loss"],
                          plan_sha256=file_hash(args.plan))
        write_json(args.output / "frequency-report.json", result)
        analysis.write_tables(result["comparisons"], args.output)
        # Preserve compact episode data for numerical reanalysis.
        (args.output / "episodes.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
        write_json(args.output / "run.json", manifest)
        write_json(args.output / "analysis-settings.json", settings)
        names = ("frequency-report.json", "run.json", "episodes.jsonl", "analysis-settings.json")
        write_json(args.output / "bundle.json", {"files_sha256": {name: file_hash(args.output / name) for name in names}})
        if args.plots:
            from .figures import plot
            plot(analysis.summarize(rows, settings["bootstrap_seed"], settings["bootstrap_repetitions"], settings["alpha"]), args.output)
    print(json.dumps({"output": str(args.output), "audit": manifest["fullgame_audit"]}, indent=2))
