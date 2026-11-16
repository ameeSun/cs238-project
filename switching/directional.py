"""Predeclared directional comparisons and dependence-preserving aggregate."""

import json
import hashlib
import math
import random
import statistics
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from .analysis import clustered_mean_ci, percentile, read_records
from .analysis import write_tables
from .config import Experiment, load_checkpoints
from .snapshots import RESTORE_METHOD
from .study import file_hash


def _groups(records: Sequence[Dict[str, Any]]) -> Dict[Tuple[str, str], Dict[str, Dict[str, Any]]]:
    groups: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = defaultdict(lambda: {"attempts": {}, "pairs": {}})
    for row in records:
        if row["type"] not in {"eligibility", "paired"}:
            continue
        group = groups[(row["source"], row["target"])]
        bucket = group["attempts" if row["type"] == "eligibility" else "pairs"]
        identity = row["source_episode"]
        if identity in bucket:
            raise ValueError("Duplicate source episode within a direction")
        bucket[identity] = row
    for group in groups.values():
        eligible = {identity for identity, row in group["attempts"].items() if row["eligible"]}
        if set(group["pairs"]) != eligible:
            raise ValueError("Eligible episodes and paired outcomes do not match")
        for row in group["pairs"].values():
            if not math.isfinite(row["delta"]) or row["delta"] != row["handoff_return"] - row["continue_return"]:
                raise ValueError("Invalid paired difference")
    return groups


def directional_statistics(main_records: Sequence[Dict[str, Any]], controls: Sequence[Dict[str, Any]],
                           settings: Dict[str, Any]) -> Dict[str, Any]:
    """Input traces/provenance must be audited by the file workflow before use."""
    family = [tuple(pair) for pair in settings["comparison_family"]]
    if len(set(family)) != len(family) or len(family) != settings["family_size"]:
        raise ValueError("Comparison family is inconsistent")
    groups, control_groups = _groups(main_records), _groups(controls)
    if set(groups) != set(family):
        raise ValueError("Observed directions differ from the frozen family")
    agents = {name for pair in family for name in pair}
    if {pair[0] for pair in control_groups} != agents or len(control_groups) != len(agents):
        raise ValueError("Each agent requires its planned copy control")
    control_count = 0
    for (source, target), group in control_groups.items():
        if source == target or len(group["attempts"]) != settings["self_control_attempts_per_agent"] or not group["pairs"]:
            raise ValueError("Copy-control count or identity is invalid")
        for row in group["pairs"].values():
            hashes = row.get("checkpoint_hashes", {})
            if not hashes.get(source) or hashes[source] != hashes.get(target) or row["delta"] != 0:
                raise ValueError("Identical-policy control failed")
            control_count += 1
    directions = []
    blocks: Dict[int, Dict[Tuple[str, str], float]] = defaultdict(dict)
    attempted_seed_sets = []
    repetitions, seed = settings["bootstrap_repetitions"], settings["bootstrap_seed"]
    for source, target in family:
        group = groups[(source, target)]
        if len(group["attempts"]) != settings["source_attempts_per_direction"]:
            raise ValueError("Fixed source-episode count was not completed")
        attempted_seed_sets.append({row["seeds"]["environment"] for row in group["attempts"].values()})
        for row in group["attempts"].values():
            if any(row[key] != settings[key] for key in ("tau", "horizon", "epsilon")):
                raise ValueError("Observed handoff settings differ from protocol")
        paired = list(group["pairs"].values())
        values = [(row["source_episode"], row["delta"]) for row in paired]
        if not values:
            raise ValueError("A planned direction has no eligible episodes")
        pointwise = clustered_mean_ci(values, seed, repetitions, settings["pointwise_alpha"])
        adjusted = clustered_mean_ci(values, seed, repetitions, settings["familywise_alpha"] / len(family))
        for row in paired:
            blocks[row["seeds"]["environment"]][(source, target)] = row["delta"]
        low, high = adjusted["ci_low"], adjusted["ci_high"]
        evidence = "unavailable" if low is None else "interval includes zero"
        if low is not None and high < 0:
            evidence = "reduction"
        elif low is not None and low > 0:
            evidence = "increase"
        directions.append({"source": source, "target": target, "attempted": len(group["attempts"]),
            "eligible": len(paired), "eligibility_rate": len(paired) / len(group["attempts"]),
            "mean_continue_return": statistics.mean(row["continue_return"] for row in paired),
            "mean_handoff_return": statistics.mean(row["handoff_return"] for row in paired),
            "mean_delta": pointwise["mean"], "pointwise_ci_low": pointwise["ci_low"],
            "pointwise_ci_high": pointwise["ci_high"], "family_ci_low": low, "family_ci_high": high,
            "family_adjusted_evidence": evidence})
    if any(seeds != attempted_seed_sets[0] for seeds in attempted_seed_sets[1:]):
        raise ValueError("Aggregate requires the shared planned environment-seed blocks")
    # One block contains all available source/receiver effects for a common seed.
    # Keeping it intact preserves shared prefixes and cross-direction dependence.
    block_values = [[blocks[environment_seed].get(pair) for pair in family]
                    for environment_seed in sorted(attempted_seed_sets[0])]
    rng = random.Random(seed)
    boot = []
    for _ in range(repetitions):
        totals, counts = [0.0] * len(family), [0] * len(family)
        for _ in block_values:
            for index, value in enumerate(rng.choice(block_values)):
                if value is not None:
                    totals[index] += value
                    counts[index] += 1
        if all(counts):
            boot.append(sum(total / count for total, count in zip(totals, counts)) / len(family))
    alpha = settings["pointwise_alpha"]
    sufficient = len(boot) >= 0.9 * repetitions and all(row["eligible"] >= 2 for row in directions)
    aggregate = {"mean_delta": statistics.mean(row["mean_delta"] for row in directions),
        "ci_low": percentile(boot, alpha / 2) if sufficient else None,
        "ci_high": percentile(boot, 1 - alpha / 2) if sufficient else None,
        "environment_seed_blocks": len(block_values), "valid_bootstrap_replicates": len(boot),
        "method": "equal-direction mean; shared environment-seed block percentile bootstrap"}
    return {"directions": directions, "aggregate": aggregate,
        "controls": {"eligible": control_count, "all_deltas_zero": True},
        "inference": {"pointwise_confidence": 1 - alpha,
            "family_confidence": 1 - settings["familywise_alpha"], "family_size": len(family),
            "method": "Bonferroni-adjusted source-episode percentile bootstrap",
            "bootstrap_seed": seed, "bootstrap_repetitions": repetitions}}


def read_audited_paired_run(directory: Path, config_path: Path, plan_path: Path,
                      checkpoint_path: Path, validation_path: Path,
                      copy_control: bool) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    manifest = json.loads((directory / "run.json").read_text())
    records = directory / "records.jsonl"
    config = Experiment.load(config_path)
    config_hash = config.digest()
    plan = json.loads(plan_path.read_text())
    validation = json.loads(validation_path.read_text())
    entries = load_checkpoints(checkpoint_path)
    needed = {agent for condition in config.conditions for agent in condition.agents}
    expected_hashes = {name: entries[name].sha256 for name in needed}
    if (manifest["checkpoint_manifest_sha256"] != file_hash(checkpoint_path)
            or plan["checkpoint_manifest_sha256"] != file_hash(checkpoint_path)
            or plan["validation_sha256"] != file_hash(validation_path)
            or manifest["plan"] != plan or config_hash not in plan["experiment_sha256"]
            or manifest["checkpoint_hashes"] != expected_hashes
            or any(validation["checkpoint_hashes"].get(name) != digest for name, digest in expected_hashes.items())
            or not validation.get("passed") or validation.get("snapshot_restore_method") != RESTORE_METHOD
            or manifest["environment"] != validation["environment"]
            or manifest["upstream_source_hashes"] != validation["upstream_source_hashes"]
            or not manifest["dependencies"]["compatible"]
            or any(manifest["dependencies"][key] != validation["dependencies"][key]
                   for key in ("installed", "python"))):
        raise ValueError("Run identities or environment differ from frozen inputs")
    checkpoint_set = hashlib.sha256(json.dumps(expected_hashes, sort_keys=True).encode()).hexdigest()
    environment_hash = hashlib.sha256(json.dumps(validation["environment"], sort_keys=True).encode()).hexdigest()
    if manifest["checkpoint_set_sha256"] != checkpoint_set or manifest["environment_sha256"] != environment_hash:
        raise ValueError("Run identity hashes do not reproduce")
    if (manifest["status"] != "complete" or file_hash(records) != manifest["records_sha256"]
            or manifest.get("snapshot_restore_method") != RESTORE_METHOD
            or manifest["study_plan_sha256"] != file_hash(plan_path)
            or manifest["configuration_sha256"] != config_hash
            or Experiment.from_dict(manifest["configuration"]).digest() != config_hash):
        raise ValueError(f"Incomplete, superseded, modified, or unplanned run: {directory}")
    traces: Dict[Tuple[str, str, str], Any] = defaultdict(hashlib.sha256)
    counts: Dict[Tuple[str, str, str], int] = defaultdict(int)
    rewards: Dict[Tuple[str, str, str], float] = defaultdict(float)
    kept = []
    expected = {}
    for condition in config.conditions:
        for seed in config.seeds:
            source, target = condition.agents
            expected[f"{condition.name}:{seed.environment}:0"] = {
                "condition": condition.name, "source": source, "target": target,
                "source_episode": f"{config.game}:{config.split}:{source}:{seed.environment}:{seed.exploration}",
                "seeds": asdict(seed), "tau": config.tau, "horizon": config.horizon,
                "game": config.game, "split": config.split, "epsilon": config.epsilon,
                "controllers": list(condition.agents), "schedule_kind": "paired", "reversed": False}
    with records.open() as stream:
        for line in stream:
            row = json.loads(line)
            planned = expected.get(row["episode_id"])
            if planned is None or any(row.get(key) != value for key, value in planned.items()):
                raise ValueError("Record identity or seed tuple differs from frozen experiment")
            if (row["config_sha256"] != config_hash or row["checkpoint_hashes"] != expected_hashes
                    or row["checkpoint_set_sha256"] != checkpoint_set or row["environment_sha256"] != environment_hash):
                raise ValueError("Record provenance differs from its run manifest")
            if row["type"] == "step":
                key = (row["episode_id"], row["phase"], row.get("branch", ""))
                values = [row[name] for name in ("decision", "action", "reward", "lives", "frames", "done", "observation_sha256")]
                traces[key].update(json.dumps(values).encode())
                counts[key] += 1
                rewards[key] += row["reward"]
            elif row["type"] in {"paired", "eligibility"}:
                kept.append(row)
    if {row["episode_id"] for row in kept if row["type"] == "eligibility"} != set(expected):
        raise ValueError("Observed attempts differ from frozen experiment")
    profiles: Dict[str, Tuple[Any, ...]] = {}
    for row in kept:
        episode, source_episode = row["episode_id"], row["source_episode"]
        prefix = (episode, "prefix", "")
        if row["type"] == "eligibility" and not row["eligible"]:
            if counts[prefix] != row["source_decisions"] or not counts[prefix]:
                raise ValueError("Ineligible episode prefix differs from its step trace")
            profile: Tuple[Any, ...] = (False, counts[prefix], traces[prefix].hexdigest())
        elif row["type"] == "paired":
            continuing, handoff = (episode, "continuation", "continue"), (episode, "continuation", "handoff")
            if (counts[prefix] != config.tau or counts[continuing] != row["continue_decisions"]
                    or counts[handoff] != row["handoff_decisions"]
                    or rewards[continuing] != row["continue_return"] or rewards[handoff] != row["handoff_return"]):
                raise ValueError("Paired summaries do not reproduce their step traces")
            if (copy_control or expected_hashes[row["source"]] == expected_hashes[row["target"]]) and traces[continuing].digest() != traces[handoff].digest():
                raise ValueError("Identical-policy control trajectories differ")
            profile = (True, counts[prefix], traces[prefix].hexdigest(),
                       traces[continuing].hexdigest(), row["continue_return"], row["continue_decisions"])
        else:
            continue
        if source_episode in profiles and profiles[source_episode] != profile:
            raise ValueError("Source prefix or counterfactual differs across receiving policies")
        profiles[source_episode] = profile
    return manifest, kept, profiles


def analyze_files(preregistration: Path, main_directory: Path, control_directory: Path,
                  output: Path, plots: bool = False) -> Dict[str, Any]:
    frozen = json.loads(preregistration.read_text())
    for name, expected in frozen["files_sha256"].items():
        if file_hash(Path(name)) != expected:
            raise ValueError(f"Frozen protocol file changed: {name}")
    paths = list(frozen["files_sha256"])
    # Roles are fixed by the explicit main/control config names in this study.
    def one(fragment: str) -> Path:
        matches = [Path(name) for name in paths if Path(name).name == fragment]
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous frozen file: {fragment}")
        return matches[0]
    main_manifest, main, profiles = read_audited_paired_run(main_directory,
        one("breakout-directional-v2.json"), one("breakout-directional-plan-v2.json"),
        one("checkpoints.json"), one("breakout-validation-replay.json"), False)
    control_manifest, controls, control_profiles = read_audited_paired_run(control_directory,
        one("breakout-directional-controls-v2.json"), one("breakout-directional-controls-plan-v2.json"),
        one("checkpoints.json"), one("breakout-validation-replay.json"), True)
    for identity, profile in control_profiles.items():
        if identity not in profiles or profiles[identity] != profile:
            raise ValueError("Copy controls and main comparisons have different source continuations")
    settings_path = one("breakout-directional-analysis.json")
    settings = json.loads(settings_path.read_text())
    result = directional_statistics(main, controls, settings)
    result["provenance"] = {"preregistration_sha256": file_hash(preregistration),
        "analysis_settings_sha256": file_hash(settings_path), "snapshot_restore_method": RESTORE_METHOD,
        "main_records_sha256": main_manifest["records_sha256"],
        "control_records_sha256": control_manifest["records_sha256"],
        "source_trajectory_audit": "same source prefixes and counterfactual trajectories across targets and controls",
        "control_trajectory_audit": "all eligible continue/copy step sequences match exactly"}
    result["aggregate"]["role"] = "secondary descriptive summary, outside the six-direction interval family"
    output.mkdir(parents=True, exist_ok=False)
    (output / "directional-report.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    for name, records in (("main-summaries.jsonl", main), ("control-summaries.jsonl", controls)):
        (output / name).write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in records))
    (output / "analysis-settings.json").write_text(settings_path.read_text())
    bundle_files = ("main-summaries.jsonl", "control-summaries.jsonl", "analysis-settings.json", "directional-report.json")
    (output / "bundle.json").write_text(json.dumps({
        "contents": "paired and eligibility summaries; full trace audits recorded in directional-report.json",
        "files_sha256": {name: file_hash(output / name) for name in bundle_files}}, indent=2, sort_keys=True) + "\n")
    write_tables(result["directions"], output)
    if plots:
        from .figures import plot
        plot_rows = []
        for effect in result["directions"]:
            template = next(row for row in main if row["type"] == "paired"
                            and (row["source"], row["target"]) == (effect["source"], effect["target"]))
            plot_rows.append(dict(template, metric="delta", mean=effect["mean_delta"],
                ci_low=effect["family_ci_low"], ci_high=effect["family_ci_high"],
                interval_label="Bonferroni intervals: six directions, family confidence 95%"))
        plot(plot_rows, output)
    return result


def reproduce_summary(bundle: Path) -> Dict[str, Any]:
    """Recompute numerical results without ROMs; this does not repeat trace audits."""
    manifest = json.loads((bundle / "bundle.json").read_text())
    names = {"main-summaries.jsonl", "control-summaries.jsonl", "analysis-settings.json", "directional-report.json"}
    if set(manifest["files_sha256"]) != names:
        raise ValueError("Summary bundle has unexpected contents")
    for name, expected in manifest["files_sha256"].items():
        if file_hash(bundle / name) != expected:
            raise ValueError(f"Summary bundle changed: {name}")
    settings = json.loads((bundle / "analysis-settings.json").read_text())
    result = directional_statistics(read_records([bundle / "main-summaries.jsonl"]),
                                    read_records([bundle / "control-summaries.jsonl"]), settings)
    saved = json.loads((bundle / "directional-report.json").read_text())
    if file_hash(bundle / "analysis-settings.json") != saved["provenance"]["analysis_settings_sha256"]:
        raise ValueError("Bundled settings differ from the audited analysis")
    # Role and provenance describe the original full-trace workflow, not this replay.
    aggregate = dict(saved["aggregate"])
    aggregate.pop("role")
    if (result["aggregate"] != aggregate or any(result[key] != saved[key]
            for key in ("directions", "controls", "inference"))):
        raise ValueError("Recomputed numerical results differ from saved analysis")
    return result
