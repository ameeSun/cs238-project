"""Paired full-game contrasts and prospective solo-score matching."""

import hashlib
import json
import math
import statistics
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from .analysis import clustered_mean_ci
from .config import Condition, EpisodeSeed, Experiment
from .study import file_hash
from .schedules import Schedule


def make_grid(game: str, agents: Sequence[str], copies: Dict[str, str], split: str,
              start: int, count: int, include_random: bool = False) -> Experiment:
    if len(agents) != 2 or len(set(agents)) != 2 or count < 1:
        raise ValueError("Choose two distinct policies and a positive episode count")
    conditions = [Condition(agent, "solo", (agent,)) for agent in agents]
    if split == "pilot":
        for agent in agents:
            for interval in (1, 1000):
                conditions.append(Condition(f"copy-{agent}-{interval}", "periodic",
                                            (agent, copies[agent]), interval))
    for kind in (("periodic", "random") if include_random else ("periodic",)):
        for interval in (1, 10, 100, 1000):
            conditions.append(Condition(f"{kind}-{interval}", kind, tuple(agents), interval, True))
    return Experiment(game, split, tuple(EpisodeSeed(n, n + 1000000, n + 2000000)
                      for n in range(start, start + count)), tuple(conditions))


def audit_run(directory: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Stream traces; verify exact planned episodes, returns, and copy trajectories."""
    manifest = json.loads((directory / "run.json").read_text())
    path = directory / "records.jsonl"
    exp = Experiment.from_dict(manifest["configuration"])
    config_hash = exp.digest()
    if (manifest["status"] != "complete" or manifest["records_sha256"] != file_hash(path)
            or manifest["configuration_sha256"] != config_hash or not exp.trace):
        raise ValueError("Require a complete hash-verified run with full traces")
    for field, value in (("checkpoint_set_sha256", manifest["checkpoint_hashes"]),
                         ("environment_sha256", manifest["environment"])):
        if manifest[field] != hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest():
            raise ValueError("Run identity hashes do not reproduce their contents")
    expected = {}
    schedules = {}
    for condition in exp.conditions:
        if condition.kind not in {"solo", "periodic", "random"}:
            raise ValueError("Full-game workflow accepts solo, periodic, and random conditions")
        for seed in exp.seeds:
            for reverse in ((False, True) if condition.balanced else (False,)):
                expected[f"{condition.name}:{seed.environment}:{int(reverse)}"] = dict(
                    condition=condition.name, schedule_kind=condition.kind, interval=condition.interval,
                    controllers=list(reversed(condition.agents)) if reverse else list(condition.agents),
                    seeds=asdict(seed), reversed=reverse, game=exp.game, split=exp.split, epsilon=exp.epsilon)
                schedules[f"{condition.name}:{seed.environment}:{int(reverse)}"] = Schedule(condition, seed.schedule, reverse)
    traces: Dict[str, Any] = defaultdict(hashlib.sha256)
    counts: Dict[str, int] = defaultdict(int)
    rewards: Dict[str, float] = defaultdict(float)
    episodes = {}
    final_steps: Dict[str, Dict[str, Any]] = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            identity = row["episode_id"]
            context = expected.get(identity)
            if (context is None or any(row.get(k) != v for k, v in context.items())
                    or row["config_sha256"] != config_hash
                    or row["checkpoint_hashes"] != manifest["checkpoint_hashes"]
                    or any(row[key] != manifest[key] for key in ("environment_sha256", "checkpoint_set_sha256"))):
                raise ValueError("Record differs from planned identities or seed tuples")
            if row["type"] == "step":
                if (row["phase"] != "full" or row["decision"] != counts[identity] or identity in episodes
                        or final_steps.get(identity, {}).get("done", False)
                        or row["controller"] != schedules[identity].controller(row["decision"])):
                    raise ValueError("Non-contiguous full-game step trace")
                values = [row[k] for k in ("decision", "action", "reward", "lives", "frames", "done", "observation_sha256")]
                traces[identity].update(json.dumps(values).encode())
                counts[identity] += 1
                rewards[identity] += row["reward"]
                final_steps[identity] = row
            elif row["type"] == "episode":
                if (identity in episodes or row["phase"] != "full" or not row["done"]
                        or row["decisions"] != counts[identity] or not counts[identity]
                        or row["return_"] != rewards[identity] or not final_steps[identity]["done"]):
                    raise ValueError("Episode summaries differ from complete step traces")
                episodes[identity] = row
    if set(episodes) != set(expected):
        raise ValueError("Missing or unplanned full-game episodes")
    solos = {(row["controllers"][0], row["seeds"]["environment"]): identity
             for identity, row in episodes.items() if row["schedule_kind"] == "solo"}
    copy_checks = 0
    for identity, row in episodes.items():
        controllers = row["controllers"]
        if len(controllers) == 2 and manifest["checkpoint_hashes"][controllers[0]] == manifest["checkpoint_hashes"][controllers[1]]:
            source = solos.get((controllers[0], row["seeds"]["environment"]))
            if source is None or traces[source].digest() != traces[identity].digest():
                raise ValueError("Copy switching differs from uninterrupted solo trajectory")
            copy_checks += 1
    manifest = dict(manifest, fullgame_audit={"exact_copy_episodes": copy_checks,
                    "complete_episodes": len(episodes), "passed": True})
    return manifest, list(episodes.values())


def frequency_layout(exp: Experiment, settings: Dict[str, Any]) -> Tuple[List[str], Dict[str, str], List[Condition]]:
    """Validate the planned baseline and switching family without game outcomes."""
    agents = settings["agents"]
    if len(agents) != 2 or len(set(agents)) != 2:
        raise ValueError("Frequency comparisons require two distinct agents")
    if (settings["intervals"] != [1, 10, 100, 1000] or not settings["schedule_kinds"]
            or len(set(settings["schedule_kinds"])) != len(settings["schedule_kinds"])
            or not set(settings["schedule_kinds"]) <= {"periodic", "random"}):
        raise ValueError("Declare periodic/random schedules and the four primary intervals")
    solo_names = {}
    for agent in agents:
        names = [c.name for c in exp.conditions if c.kind == "solo" and c.agents == (agent,)]
        if len(names) != 1:
            raise ValueError("Each selected agent requires exactly one solo baseline")
        solo_names[agent] = names[0]
    switching = [c for c in exp.conditions if c.kind in {"periodic", "random"} and set(c.agents) == set(agents)]
    actual = {(c.kind, c.interval) for c in switching}
    planned = {(kind, interval) for kind in settings["schedule_kinds"] for interval in settings["intervals"]}
    if actual != planned or len(switching) != len(planned) or any(not c.balanced for c in switching):
        raise ValueError("Switching grid differs from the planned balanced comparison family")
    return agents, solo_names, switching


def frequency_statistics(rows: Sequence[Dict[str, Any]], exp: Experiment,
                         settings: Dict[str, Any]) -> Dict[str, Any]:
    agents, solo_names, switching = frequency_layout(exp, settings)
    expected = {(c.name, s.environment, reverse) for c in exp.conditions for s in exp.seeds
                for reverse in ((False, True) if c.balanced else (False,))}
    observed = {}
    for row in rows:
        key = (row["condition"], row["seeds"]["environment"], row["reversed"])
        if key in observed or key not in expected or not math.isfinite(row["return_"]):
            raise ValueError("Duplicate, unexpected, or invalid full-game result")
        observed[key] = row["return_"]
    if set(observed) != expected:
        raise ValueError("Cannot analyze an incomplete condition grid")
    # Three comparisons per schedule: each solo and their descriptive mean.
    family_size = len(switching) * 3
    comparisons = []
    for condition in switching:
        returns = []
        differences: Dict[str, List[Tuple[str, float]]] = {agent: [] for agent in agents}
        differences["solo_mean_descriptive"] = []
        for seed in exp.seeds:
            switching_return = statistics.mean(observed[(condition.name, seed.environment, reverse)] for reverse in (False, True))
            baselines = {agent: observed[(solo_names[agent], seed.environment, False)] for agent in agents}
            returns.append((str(seed.environment), switching_return))
            for agent in agents:
                differences[agent].append((str(seed.environment), switching_return - baselines[agent]))
            differences["solo_mean_descriptive"].append((str(seed.environment), switching_return - statistics.mean(baselines.values())))
        for baseline, values in differences.items():
            pointwise = clustered_mean_ci(values, settings["bootstrap_seed"], settings["bootstrap_repetitions"], settings["alpha"])
            adjusted = clustered_mean_ci(values, settings["bootstrap_seed"], settings["bootstrap_repetitions"], settings["alpha"] / family_size)
            comparisons.append(dict(condition=condition.name, schedule_kind=condition.kind, interval=condition.interval,
                baseline=baseline, mean_switching_return=statistics.mean(v for _, v in returns),
                mean_delta=pointwise["mean"], pointwise_ci_low=pointwise["ci_low"], pointwise_ci_high=pointwise["ci_high"],
                family_ci_low=adjusted["ci_low"], family_ci_high=adjusted["ci_high"], seed_blocks=len(exp.seeds)))
    return {"comparisons": comparisons, "family_size": family_size,
            "method": "paired seed-block percentile bootstrap; average starting orientations before differencing; Bonferroni family",
            "baseline_note": "solo mean is descriptive; compare with each solo separately",
            "full_episode_results": len(rows), "split": exp.split}


def score_matching(rows: Sequence[Dict[str, Any]], exp: Experiment, rule: Dict[str, Any],
                   checkpoint_hashes: Dict[str, str]) -> Dict[str, Any]:
    agents = rule["agents"]
    margin = rule["margin"]
    if (len(agents) != 2 or len(set(agents)) != 2 or type(margin) not in (int, float)
            or not math.isfinite(margin) or margin <= 0 or exp.split != "calibration"
            or rule["configuration_sha256"] != exp.digest()):
        raise ValueError("Require a frozen calibration rule, two agents, and a positive margin")
    if len(exp.conditions) != 2 or {c.agents for c in exp.conditions if c.kind == "solo"} != {(a,) for a in agents}:
        raise ValueError("Matching requires exactly the two planned solo conditions")
    expected = {(a, s.environment): s for a in agents for s in exp.seeds}
    values = {}
    environments = set()
    for row in rows:
        if row["type"] != "episode" or row.get("phase") != "full":
            continue
        agent = row["controllers"][0]
        key = (agent, row["seeds"]["environment"])
        if (key not in expected or key in values or row["split"] != "calibration" or row["schedule_kind"] != "solo"
                or row["config_sha256"] != exp.digest() or row["seeds"] != asdict(expected[key])
                or row["checkpoint_hashes"].get(agent) != checkpoint_hashes[agent]
                or row["epsilon"] != exp.epsilon or row["game"] != exp.game
                or not math.isfinite(row["return_"])):
            raise ValueError("Matching input differs from frozen solo identities or seeds")
        environments.add(row["environment_sha256"])
        values[key] = row["return_"]
    if set(values) != set(expected) or len(environments) != 1:
        raise ValueError("Matching requires complete common-environment solo calibration")
    a, b = agents
    differences = [(str(s.environment), values[(a, s.environment)] - values[(b, s.environment)]) for s in exp.seeds]
    estimate = clustered_mean_ci(differences, rule["bootstrap_seed"], rule["bootstrap_repetitions"], rule["alpha"])
    established = estimate["ci_low"] is not None and estimate["ci_low"] > -margin and estimate["ci_high"] < margin
    return dict(agents=agents, margin=margin, **estimate, equivalence_established=established,
                selected_agents=agents if established else [], score_matching_asserted=established,
                solo_means={agent: statistics.mean(values[(agent, s.environment)] for s in exp.seeds) for agent in agents},
                interpretation="equivalence within the chosen score margin supported by the bootstrap interval" if established
                else "equivalence not established; this does not prove different skill",
                checkpoint_hashes=checkpoint_hashes, calibration_environment_seeds=[s.environment for s in exp.seeds],
                configuration_sha256=exp.digest(), method="paired seed bootstrap interval contained strictly inside +/- margin")
