"""Episode-clustered descriptive inference; no automatic claim of equivalence."""

import csv
import itertools
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import AbstractSet, Any, Dict, List, Optional, Sequence, Tuple

from .diagnostics import REPRESENTATION
from .provenance import Panel


def read_records(paths: Sequence[Path], kinds: Optional[AbstractSet[str]] = None) -> List[Dict[str, Any]]:
    records = []
    for path in paths:
        with path.open() as stream:
            for line in stream:
                if line.strip():
                    record = json.loads(line)
                    if kinds is None or record.get("type") in kinds:
                        records.append(record)
    return records


def percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def clustered_mean_ci(values: Sequence[Tuple[str, float]], bootstrap_seed: int = 0,
                      repetitions: int = 2000, alpha: float = 0.05) -> Dict[str, Any]:
    if not values or repetitions < 100 or not 0 < alpha < 1:
        raise ValueError("Need observations, at least 100 replicates, and alpha in (0,1)")
    clusters: Dict[str, List[float]] = defaultdict(list)
    for identity, value in values:
        if not math.isfinite(value):
            raise ValueError("Non-finite outcome")
        clusters[identity].append(value)
    # Observation-weighted mean; resampling retains all snapshots in each source episode.
    grouped = list(clusters.values())
    rng = random.Random(bootstrap_seed)
    point = statistics.mean(value for _, value in values)
    if len(grouped) < 2:
        return {"mean": point, "ci_low": None, "ci_high": None,
                "source_episodes": len(grouped), "observations": len(values),
                "warning": "Insufficient independent source episodes for an interval"}
    boot = []
    for _ in range(repetitions):
        sampled = [rng.choice(grouped) for _ in grouped]
        boot.append(statistics.mean(v for group in sampled for v in group))
    return {"mean": point, "ci_low": percentile(boot, alpha / 2),
            "ci_high": percentile(boot, 1 - alpha / 2),
            "source_episodes": len(grouped), "observations": len(values)}


def summarize(records: Sequence[Dict[str, Any]], bootstrap_seed: int = 0,
              repetitions: int = 2000, alpha: float = 0.05) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[Any, ...], List[Tuple[str, float]]] = defaultdict(list)
    eligibility: Dict[Tuple[Any, ...], List[bool]] = defaultdict(list)
    seen = set()
    for row in records:
        kind = row["type"]
        if kind not in {"episode", "paired", "eligibility"}:
            continue
        if kind == "episode" and row["phase"] != "full":
            continue
        identity = (Panel.from_record(row), row["episode_id"], kind)
        if identity in seen:
            raise ValueError("Duplicate episode records; do not count a repeated run as new data")
        seen.add(identity)
        key = (Panel.from_record(row), row["condition"],
               row["schedule_kind"], row["interval"], row.get("source", ""),
               row.get("target", ""), tuple(sorted(row.get("controllers", []))),
               row.get("tau"), row.get("horizon"))
        if kind == "eligibility":
            eligibility[key].append(row["eligible"])
        else:
            # Both starting orientations for the same environment seed form one cluster.
            cluster = row.get("source_episode", str(row["seeds"]["environment"]))
            groups[key].append((cluster, row["delta"] if kind == "paired" else row["return_"]))
    output = []
    for key in sorted(set(groups) | set(eligibility)):
        names = ("condition", "schedule_kind", "interval", "source", "target", "controllers", "tau", "horizon")
        result: Dict[str, Any] = dict(key[0].fields(), **dict(zip(names, key[1:])))
        result["metric"] = "delta" if result["schedule_kind"] == "paired" else "return"
        if groups[key]:
            result.update(clustered_mean_ci(groups[key], bootstrap_seed, repetitions, alpha))
        else:
            result.update(mean=None, ci_low=None, ci_high=None, source_episodes=0, observations=0)
        if eligibility[key]:
            result["eligible_episodes"] = sum(eligibility[key])
            result["attempted_episodes"] = len(eligibility[key])
            result["eligibility_rate"] = statistics.mean(eligibility[key])
        result["alpha"] = alpha
        result["interval_scope"] = "pointwise descriptive; no multiplicity adjustment"
        output.append(result)
    for result in output:
        if result["schedule_kind"] not in {"single", "periodic", "random"}:
            continue
        same_panel = [row for row in output if all(row[key] == result[key] for key in
                      ("game", "split", "epsilon", "config_sha256", "checkpoint_set_sha256", "environment_sha256"))]
        references = {row["controllers"][0]: row["mean"] for row in same_panel
                      if row["schedule_kind"] == "solo"}
        values = [references[name] for name in result["controllers"] if name in references]
        if len(values) == 2:
            result["solo_means"] = {name: references[name] for name in result["controllers"]}
            result["descriptive_solo_mean"] = statistics.mean(values)
            result["return_minus_descriptive_solo_mean"] = result["mean"] - statistics.mean(values)
    return output


def write_tables(rows: Sequence[Dict[str, Any]], destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "summary.json").write_text(json.dumps(list(rows), indent=2, allow_nan=False) + "\n")
    if rows:
        fields = sorted({key for row in rows for key in row})
        with (destination / "summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def select_checkpoints(records: Sequence[Dict[str, Any]], candidates: Dict[str, Any],
                       reference: float, matching_fraction: float,
                       minimum_score: float, minimum_episodes: int = 20,
                       epsilon: float = 0.001) -> Dict[str, Any]:
    if (type(reference) not in (int, float) or type(matching_fraction) not in (int, float)
            or not math.isfinite(reference) or reference <= 0 or not 0 < matching_fraction < 1):
        raise ValueError("A positive fixed reference and matching fraction in (0,1) are required")
    if any(row.get("split") == "final" for row in records):
        raise ValueError("Final evaluation data cannot be used for checkpoint selection")
    if (type(minimum_score) not in (int, float) or not math.isfinite(minimum_score)
            or type(minimum_episodes) is not int or minimum_episodes < 1):
        raise ValueError("A finite performance floor and positive calibration count are required")
    if len({candidate.game for candidate in candidates.values()}) != 1:
        raise ValueError("Select checkpoints separately for each game")
    grouped: Dict[str, List[float]] = defaultdict(list)
    seeds = set()
    observed = set()
    environments = set()
    for row in records:
        if row["type"] == "episode" and row["split"] == "calibration" and row["schedule_kind"] == "solo":
            identity = row["controller"] if "controller" in row else row["condition"]
            if identity not in candidates:
                raise ValueError(f"Solo condition must identify a manifest candidate: {identity}")
            candidate = candidates[identity]
            if row.get("checkpoint_hashes", {}).get(identity) != candidate.sha256:
                raise ValueError(f"Calibration evidence does not match current checkpoint: {identity}")
            if row["game"] != candidate.game or row["epsilon"] != epsilon:
                raise ValueError("Calibration game/exploration settings differ from the selection rule")
            if candidate.algorithm != "DQN" or candidate.protocol != "modern":
                raise ValueError("Primary selection requires modern DQN")
            environments.add(row.get("environment_sha256", "unrecorded"))
            if len(environments) > 1:
                raise ValueError("Calibration candidates were evaluated under different environment settings")
            episode = (identity, row["seeds"]["environment"])
            if episode in observed:
                raise ValueError("Duplicate calibration episode")
            observed.add(episode)
            grouped[identity].append(row["return_"])
            seeds.add(row["seeds"]["environment"])
    means = {identity: statistics.mean(values) for identity, values in grouped.items()}
    eligible = sorted(identity for identity, mean in means.items()
                      if mean >= minimum_score and len(grouped[identity]) >= minimum_episodes
                      and candidates[identity].copy_of is None)
    margin = reference * matching_fraction
    chosen: Tuple[str, ...] = ()
    for size in (3, 2):
        matches = [group for group in itertools.combinations(eligible, size)
                   if len({candidates[name].training_seed for name in group}) == size
                   and max(means[name] for name in group) - min(means[name] for name in group) <= margin]
        if matches:
            # Prefer three matched runs, then strongest worst-case mean, then mean sum.
            # Lexicographic IDs break exact ties deterministically.
            chosen = min(matches, key=lambda group: (-min(means[name] for name in group),
                                                     -sum(means[name] for name in group), group))
            break
    pairs = [list(pair) for pair in itertools.combinations(chosen, 2)]
    return {"candidate_means": means, "candidate_counts": {k: len(v) for k, v in grouped.items()},
            "selected_agents": list(chosen), "minimum_calibration_episodes": minimum_episodes,
            "approximately_score_matched_pairs": pairs,
            "reference_score": reference, "matching_fraction": matching_fraction,
            "matching_margin": margin, "minimum_score": minimum_score,
            "calibration_environment_seeds": sorted(seeds),
            "selection_outcome": "suitable_pairs" if pairs else "no_suitable_pair"}


def diagnostics(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    observations = [r for r in records if r["type"] == "observation"]
    baseline: Dict[Tuple[Any, ...], List[List[float]]] = defaultdict(list)
    def reference_key(row: Dict[str, Any], controller: str) -> Tuple[Any, ...]:
        return (row["game"], controller, row.get("checkpoint_hashes", {}).get(controller, "unrecorded"),
                row.get("environment_sha256", "unrecorded"), row["epsilon"],
                row.get("representation", REPRESENTATION))
    for row in observations:
        if row["split"] == "calibration" and row["schedule_kind"] == "solo" and "features" in row:
            baseline[reference_key(row, row["controller"])].append(row["features"])
    output = []
    for row in observations:
        actions = row["greedy_actions"]
        for a, b in itertools.combinations(sorted(actions), 2):
            output.append({**Panel.from_record(row).fields(), "metric": "action_disagreement", "episode_id": row["episode_id"],
                           "game": row["game"], "split": row["split"], "condition": row["condition"],
                           "decision": row["decision"], "agents": [a, b],
                           "value": int(actions[a] != actions[b])})
        if row.get("handoff_observation", False) and "features" in row:
            references = baseline[reference_key(row, row["target"])]
            value = None
            if references:
                x = row["features"]
                value = min(math.sqrt(sum((a - b) ** 2 for a, b in zip(x, reference)))
                            for reference in references)
            output.append({**Panel.from_record(row).fields(), "metric": "visitation_mismatch", "game": row["game"],
                           "episode_id": row["episode_id"], "condition": row["condition"],
                           "source": row["source"], "target": row["target"], "value": value,
                           "reference_observations": len(references),
                           "representation": row.get("representation", REPRESENTATION)})
    return output


def normalize(rows: Sequence[Dict[str, Any]], references: Dict[str, float]) -> List[Dict[str, Any]]:
    output = []
    for row in rows:
        reference = references[row["game"]]
        if not math.isfinite(reference) or reference <= 0:
            raise ValueError("Normalization references must be finite and positive")
        scaled = dict(row, normalization_reference=reference)
        for key in ("mean", "ci_low", "ci_high"):
            scaled[key] = None if row[key] is None else row[key] / reference
        output.append(scaled)
    return output
