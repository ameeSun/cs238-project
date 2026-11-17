"""Predeclared category effects and paired common-launch attenuation."""

import hashlib
import json
import math
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from .analysis import clustered_mean_ci, write_tables
from .config import load_checkpoints
from .study import file_hash


CATEGORIES = ("waiting_launch", "active_no_recent_reward", "active_recent_reward")


def launch_statistics(pairs: Sequence[Dict[str, Any]], bank: Sequence[Dict[str, Any]],
                      settings: Dict[str, Any]) -> Dict[str, Any]:
    indexed = {row["case_id"]: row for row in bank}
    if len(indexed) != len(bank):
        raise ValueError("Duplicate source episode in state bank")
    outcomes: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for row in pairs:
        identity = (row["case_id"], row["stage"])
        state = indexed.get(row["case_id"])
        if (identity in outcomes or state is None or not state["eligible"] or state["context"] != row["category"]
                or (row["source"], row["target"]) != (state["source"], state["target"])
                or not math.isfinite(row["delta"]) or row["delta"] != row["handoff_return"] - row["continue_return"]):
            raise ValueError("Invalid, duplicate, or misclassified paired continuation")
        outcomes[identity] = row
    expected = {(r["case_id"], stage) for r in bank if r["eligible"] and r["context"] in CATEGORIES
                for stage in (("natural", "standardized_launch") if r["context"] == "waiting_launch" else ("natural",))}
    if set(outcomes) != expected:
        raise ValueError("Missing or unexpected natural/normalized continuations")
    groups: Dict[Tuple[str, str, str], List[Tuple[str, float]]] = defaultdict(list)
    case_effects = []
    for state in bank:
        if (state["case_id"], "natural") not in outcomes:
            continue
        natural = outcomes[(state["case_id"], "natural")]
        source, category, episode = state["source"], state["context"], state["source_episode"]
        groups[(source, category, "natural")].append((episode, natural["delta"]))
        row = dict(case_id=state["case_id"], source=source, target=state["target"], category=category,
                   natural_delta=natural["delta"], source_episode=episode,
                   natural_continue_return=natural["continue_return"], natural_handoff_return=natural["handoff_return"])
        if category == "waiting_launch":
            normalized = outcomes[(state["case_id"], "standardized_launch")]
            attenuation = natural["delta"] - normalized["delta"]
            groups[(source, category, "standardized_launch")].append((episode, normalized["delta"]))
            groups[(source, category, "attenuation")].append((episode, attenuation))
            row.update(normalized_delta=normalized["delta"], attenuation=attenuation,
                       normalized_continue_return=normalized["continue_return"], normalized_handoff_return=normalized["handoff_return"])
        case_effects.append(row)
    summary, coverage = [], []
    for source, target in (("seed0", "seed2"), ("seed2", "seed0")):
        attempted = [r for r in bank if r["source"] == source]
        coverage.append(dict(source=source, attempted=len(attempted), eligible=sum(r["eligible"] for r in attempted),
            categories={category: sum(r["eligible"] and r["context"] == category for r in attempted) for category in CATEGORIES},
            unclassified=sum(r["eligible"] and r["context"] is None for r in attempted)))
        family = [(category, "natural") for category in CATEGORIES] + [
            ("waiting_launch", "standardized_launch"), ("waiting_launch", "attenuation")]
        for category, stage in family:
            values = groups[(source, category, stage)]
            if values:
                point = clustered_mean_ci(values, settings["bootstrap_seed"], settings["bootstrap_repetitions"], settings["alpha"])
                adjusted = clustered_mean_ci(values, settings["bootstrap_seed"], settings["bootstrap_repetitions"], settings["alpha"] / 10)
            else:
                point = adjusted = dict(mean=None, ci_low=None, ci_high=None)
            summary.append(dict(source=source, target=target, category=category, stage=stage, episodes=len(values),
                mean_delta=point["mean"], pointwise_ci_low=point["ci_low"], pointwise_ci_high=point["ci_high"],
                family_ci_low=adjusted["ci_low"], family_ci_high=adjusted["ci_high"],
                small_or_missing=len(values) < settings["minimum_category_episodes"]))
    return dict(summary=summary, case_effects=case_effects, coverage=coverage, family_size=10,
        method="source-episode percentile bootstrap; ten fixed Bonferroni comparisons, including missing cells",
        attenuation_definition="natural handoff delta minus post-common-launch handoff delta, paired within saved source state",
        limitations=["categories condition on source trajectories", "normalization is a specified intervention, not a complete mediation analysis",
                     "no solo-score equivalence claim", "sparse and missing category cells remain inconclusive"])


def analyze_files(args: Any) -> None:
    from .cli import write_json
    from .launch_study import load_plan, classify_context
    _, config, exp = load_plan(args)
    manifest = json.loads((args.run / "run.json").read_text())
    records = args.run / "records.jsonl"
    bank_dir = Path(manifest["bank_path"])
    bank_metadata = json.loads((bank_dir / "bank-run.json").read_text())
    validation = json.loads(args.validation.read_text())
    entries = load_checkpoints(args.manifest)
    expected_hashes = {name: entries[name].sha256 for name in ("seed0", "seed2", "seed0-copy", "seed2-copy")}
    if (manifest["status"] != "complete" or manifest["records_sha256"] != file_hash(records)
            or manifest["plan_sha256"] != file_hash(args.plan)
            or manifest["bank_sha256"] != file_hash(bank_dir / "bank.jsonl")
            or manifest["bank_manifest_sha256"] != file_hash(bank_dir / "bank-run.json")
            or not manifest["copy_controls_passed"]):
        raise ValueError("Incomplete, changed, or unplanned launch-state evaluation")
    if (manifest["configuration"] != config or bank_metadata["configuration"] != config
            or bank_metadata["status"] != "complete" or bank_metadata["plan_sha256"] != file_hash(args.plan)
            or bank_metadata["bank_sha256"] != manifest["bank_sha256"]
            or bank_metadata["checkpoint_manifest_sha256"] != file_hash(args.manifest)
            or bank_metadata["completed_utc"] > manifest["started_utc"]
            or manifest["checkpoint_hashes"] != expected_hashes
            or any(m["environment"] != validation["environment"] for m in (manifest, bank_metadata))
            or any(not m["dependencies"]["compatible"] or any(m["dependencies"][key] != validation["dependencies"][key]
                for key in ("installed", "python")) for m in (manifest, bank_metadata))):
        raise ValueError("Study identities, dependency environment, or bank-before-outcomes ordering differ from plan")
    bank = [json.loads(line) for line in (bank_dir / "bank.jsonl").read_text().splitlines()]
    states = {r["case_id"]: r for r in bank}
    expected_states = {f"{c.agents[0]}-{s.environment}": (c.agents, asdict(s)) for c in exp.conditions for s in exp.seeds}
    if len(states) != len(bank) or set(states) != set(expected_states):
        raise ValueError("State bank does not cover the exact frozen source attempts")
    for state in bank:
        agents, seeds = expected_states[state["case_id"]]
        if ((state["source"], state["target"]) != agents or state["seeds"] != seeds
                or state["source_episode"] != f"Breakout:launch:{agents[0]}:{seeds['environment']}:{seeds['exploration']}"
                or (state["eligible"] and (state["decisions"] != exp.tau or state["context"] != classify_context(
                    state["recent_history"], config["recent_window"], config["waiting_window"], config["motion_window"])))):
            raise ValueError("Source seeds, clock, or category differ from the frozen cohort")
    control_cases = set()
    seen_contexts: Dict[Tuple[str, str], int] = defaultdict(int)
    for state in bank:
        if state["eligible"] and state["context"] in CATEGORIES:
            context = (state["source"], state["context"])
            if seen_contexts[context] < config["copy_controls_per_context"]:
                control_cases.add(state["case_id"])
            seen_contexts[context] += 1
    starts: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    digests: Dict[Tuple[str, str, str], Any] = {}
    counts: Dict[Tuple[str, str, str], int] = defaultdict(int)
    rewards: Dict[Tuple[str, str, str], float] = defaultdict(float)
    last_done: Dict[Tuple[str, str, str], bool] = {}
    pairs, excluded = [], set()
    with records.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["launch_plan_sha256"] != manifest["plan_sha256"] or row["checkpoint_hashes"] != manifest["checkpoint_hashes"]:
                raise ValueError("Trace metadata differs from its frozen run")
            state = states.get(row["case_id"])
            if state is None or any(row[k] != state[k] for k in ("source", "source_episode", "seeds")):
                raise ValueError("Trace source identity differs from frozen bank")
            expected_target = state["source"] + "-copy" if row["type"] == "handoff" and row.get("branch") == "copy" else state["target"]
            if row["target"] != expected_target:
                raise ValueError("Handoff event or continuation receiver differs from bank")
            if row["type"] == "excluded":
                if row["case_id"] in excluded:
                    raise ValueError("Repeated exclusion")
                excluded.add(row["case_id"])
                continue
            if row["category"] != state["context"] or row["stage"] not in (
                    ("natural", "standardized_launch") if state["context"] == "waiting_launch" else ("natural",)):
                raise ValueError("Trace category or intervention differs from frozen bank")
            actions = row["launch_actions"]
            if ((row["stage"] == "natural" and actions) or (row["stage"] == "standardized_launch"
                    and (not actions or len(actions) > config["launch_max_decisions"] or any(a != 1 for a in actions)))):
                raise ValueError("Invalid common launch action sequence")
            key = (row["case_id"], row["stage"], row.get("branch", ""))
            if row["type"] == "branch_start":
                if key in starts:
                    raise ValueError("Repeated continuation start")
                starts[key] = row
                digests[key] = hashlib.sha256()
                if row["decision"] != state["decisions"] + len(actions):
                    raise ValueError("Handoff clock changed or launch duration was omitted")
                if row["stage"] == "natural" and any(row[k] != state[k] for k in ("native_state_sha256", "observation_sha256")):
                    raise ValueError("Natural continuation changed the bank state")
                if row["stage"] == "standardized_launch" and not row["ball"]["present"]:
                    raise ValueError("Common launch did not produce an active ball")
            elif row["type"] == "step":
                if (key not in starts or row["decision"] != starts[key]["decision"] + counts[key]
                        or last_done.get(key, False)):
                    raise ValueError("Non-contiguous branch trace")
                controller = {"continue": row["source"], "handoff": row["target"], "copy": row["source"] + "-copy"}.get(row["branch"])
                if row["controller"] != controller:
                    raise ValueError("Wrong continuation policy identity")
                digests[key].update(json.dumps([row[k] for k in
                    ("decision", "action", "reward", "lives", "frames", "done", "observation_sha256")]).encode())
                counts[key] += 1
                rewards[key] += row["reward"]
                last_done[key] = row["done"]
            elif row["type"] == "paired":
                if row["copy_control"] != (row["case_id"] in control_cases):
                    raise ValueError("Copy-control assignment differs from frozen rule")
                branch_names = ("continue", "handoff", "copy") if row["copy_control"] else ("continue", "handoff")
                reference = starts[(row["case_id"], row["stage"], "continue")]
                for branch in branch_names:
                    identity = (row["case_id"], row["stage"], branch)
                    start = starts[identity]
                    if (any(start[k] != reference[k] for k in
                            ("native_state_sha256", "observation_sha256", "exploration_rng_sha256", "decision"))
                            or digests[identity].hexdigest() != row["trace_sha256"][branch]):
                        raise ValueError("Branch starting states or saved traces differ")
                    if branch != "copy" and (counts[identity] != row[branch + "_decisions"] or rewards[identity] != row[branch + "_return"]):
                        raise ValueError("Continuation rewards/lengths differ from traces")
                    if counts[identity] > exp.horizon or (counts[identity] < exp.horizon and not last_done[identity]):
                        raise ValueError("Continuation did not complete its horizon or terminate")
                if row["copy_control"] and row["trace_sha256"]["copy"] != row["trace_sha256"]["continue"]:
                    raise ValueError("Copy control failed")
                pairs.append(row)
    expected_excluded = {r["case_id"] for r in bank if not r["eligible"] or r["context"] is None}
    if excluded != expected_excluded:
        raise ValueError("Excluded state coverage differs from bank")
    expected_starts = {(r["case_id"], r["stage"], branch) for r in pairs
                       for branch in (("continue", "handoff", "copy") if r["copy_control"] else ("continue", "handoff"))}
    if set(starts) != expected_starts or sum(r["copy_control"] for r in pairs) != manifest["copy_controls"]:
        raise ValueError("Orphan branches or incomplete copy-control evidence")
    result = launch_statistics(pairs, bank, config["analysis"])
    result.update(provenance=dict(plan_sha256=manifest["plan_sha256"], records_sha256=manifest["records_sha256"],
                  bank_sha256=manifest["bank_sha256"]), copy_controls=manifest["copy_controls"], copy_controls_passed=True,
                  inference_role="pilot diagnostics only" if exp.split == "pilot" else "prospectively specified fresh-episode comparisons")
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "launch-report.json", result)
    write_tables(result["summary"], args.output)
    for name, rows in (("paired.jsonl", pairs), ("bank.jsonl", bank)):
        (args.output / name).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    write_json(args.output / "analysis-settings.json", config["analysis"])
    write_json(args.output / "evaluation-metadata.json", manifest)
    write_json(args.output / "bank-metadata.json", json.loads((bank_dir / "bank-run.json").read_text()))
    names = ("launch-report.json", "paired.jsonl", "bank.jsonl", "analysis-settings.json", "evaluation-metadata.json", "bank-metadata.json")
    write_json(args.output / "bundle.json", {"files_sha256": {name: file_hash(args.output / name) for name in names}})
    plot_results(result["summary"], args.output)
    print(json.dumps({"output": str(args.output), "coverage": result["coverage"], "summary": result["summary"]}, indent=2))


def reproduce_bundle(directory: Path) -> Dict[str, Any]:
    names = {"launch-report.json", "paired.jsonl", "bank.jsonl", "analysis-settings.json", "evaluation-metadata.json", "bank-metadata.json"}
    bundle = json.loads((directory / "bundle.json").read_text())
    if set(bundle["files_sha256"]) != names:
        raise ValueError("Incomplete controlled-launch summary bundle")
    for name, expected in bundle["files_sha256"].items():
        if file_hash(directory / name) != expected:
            raise ValueError("Controlled-launch bundle changed: " + name)
    pairs = [json.loads(line) for line in (directory / "paired.jsonl").read_text().splitlines()]
    bank = [json.loads(line) for line in (directory / "bank.jsonl").read_text().splitlines()]
    result = launch_statistics(pairs, bank, json.loads((directory / "analysis-settings.json").read_text()))
    saved = json.loads((directory / "launch-report.json").read_text())
    if any(result[key] != saved[key] for key in result):
        raise ValueError("Recomputed launch-state statistics differ")
    return dict(numerical_reproduction="passed", comparisons=result["family_size"],
                caveat="Summary reproduction does not repeat emulator replay or the full trace audit")


def plot_results(rows: Sequence[Dict[str, Any]], output: Path) -> None:
    import os
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True, sharex=True)
    for ax, source in zip(axes, ("seed0", "seed2")):
        selected = [r for r in rows if r["source"] == source]
        labels = []
        for i, row in enumerate(selected):
            title = {"waiting_launch": "Waiting", "active_no_recent_reward": "Moving, no recent reward",
                     "active_recent_reward": "Moving, recent reward"}[row["category"]]
            if row["stage"] == "standardized_launch":
                title += ": common launch"
            elif row["stage"] == "attenuation":
                title += ": reduction"
            labels.append(f"{title} (n={row['episodes']})")
            if row["mean_delta"] is not None:
                color = "gray" if row["small_or_missing"] else "tab:blue"
                ax.plot(row["mean_delta"], i, "o", color=color)
                if row["family_ci_low"] is not None:
                    ax.hlines(i, row["family_ci_low"], row["family_ci_high"], color=color)
        ax.axvline(0, linestyle=":", color="black")
        target = "seed2" if source == "seed0" else "seed0"
        ax.set(yticks=range(len(labels)), yticklabels=labels, xlabel="Effect in Breakout points", title=source + " → " + target)
        ax.invert_yaxis()
    fig.suptitle("Controlled launch study: ten-comparison adjusted intervals\nGray: fewer than ten source states")
    for suffix in ("png", "pdf"):
        fig.savefig(output / ("controlled-launch-effects." + suffix), dpi=180)
    plt.close(fig)
