"""Exploratory disagreement and pre-handoff state stratification, with exact replay."""

import json
import math
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from .analysis import clustered_mean_ci, percentile, write_tables
from .config import Experiment, load_checkpoints
from .directional import read_audited_paired_run
from .frequency import audit_run
from .policies import ALEEnvironment, TorchPolicy, dependency_report, load_upstream
from .runner import observation_hash
from .study import file_hash


ACTION_NAMES = ["NOOP", "FIRE", "RIGHT", "LEFT"]


def band(value: float, boundaries: Sequence[int]) -> str:
    lower = 0
    for upper in boundaries:
        if value < upper:
            return f"{lower}-{upper - 1}"
        lower = upper
    return f"{lower}+"


def prehandoff_features(prefix: Sequence[Dict[str, Any]], initial_lives: int,
                       greedy: Dict[str, int], settings: Dict[str, Any]) -> Dict[str, Any]:
    if not prefix:
        raise ValueError("Cannot characterize an empty source prefix")
    window = settings["recent_window"]
    recent = prefix[-window:]
    before_lives = prefix[-window - 1]["lives"] if len(prefix) > window else initial_lives
    drought = 0
    for row in reversed(prefix):
        if row["reward"] != 0:
            break
        drought += 1
    a, b = settings["agents"]
    reward = sum(row["reward"] for row in prefix)
    return dict(lives=str(prefix[-1]["lives"]), prefix_reward=band(reward, settings["prefix_reward_boundaries"]),
                recent_reward="positive" if sum(r["reward"] for r in recent) > 0 else "zero",
                recent_life_loss="yes" if min(r["lives"] for r in recent) < before_lives else "no",
                reward_drought=band(drought, settings["reward_drought_boundaries"]),
                greedy_agreement="agree" if greedy[a] == greedy[b] else "disagree",
                prefix_reward_value=reward, reward_drought_value=drought,
                lives_lost=initial_lives - prefix[-1]["lives"], greedy_actions=greedy)


def disagreement_summary(samples: Sequence[Dict[str, Any]], settings: Dict[str, Any]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[str, str], Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in samples:
        groups[(row["cohort"], row["source"])][row["source_episode"]].append(row)
    output = []
    a, b = settings["agents"]
    for (cohort, source), episodes in sorted(groups.items()):
        matrix = [[0] * 4 for _ in range(4)]
        counts = []
        for rows in episodes.values():
            for row in rows:
                matrix[row["greedy_actions"][a]][row["greedy_actions"][b]] += 1
            counts.append((sum(row["greedy_actions"][a] != row["greedy_actions"][b] for row in rows), len(rows)))
        rng = random.Random(settings["bootstrap_seed"])
        bootstrap = []
        for _ in range(settings["bootstrap_repetitions"]):
            selected = [rng.choice(counts) for _ in counts]
            bootstrap.append(sum(d for d, _ in selected) / sum(n for _, n in selected))
        alpha = settings["alpha"]
        equal_episode = clustered_mean_ci([(episode, sum(r["disagree"] for r in rows) / len(rows))
                                          for episode, rows in episodes.items()], settings["bootstrap_seed"],
                                         settings["bootstrap_repetitions"], alpha)
        output.append(dict(cohort=cohort, source=source, episodes=len(episodes), samples=sum(n for _, n in counts),
            disagreement_rate=sum(d for d, _ in counts) / sum(n for _, n in counts),
            ci_low=percentile(bootstrap, alpha / 2) if len(counts) > 1 else None,
            ci_high=percentile(bootstrap, 1 - alpha / 2) if len(counts) > 1 else None,
            equal_episode_rate=equal_episode["mean"], equal_episode_ci_low=equal_episode["ci_low"],
            equal_episode_ci_high=equal_episode["ci_high"], confusion_counts=matrix,
            confusion_rows=a, confusion_columns=b, action_names=ACTION_NAMES))
    return output


def state_summary(cases: Sequence[Dict[str, Any]], settings: Dict[str, Any]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[str, str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    seen = set()
    for case in cases:
        identity = (case["source"], case["target"], case["source_episode"])
        if identity in seen:
            raise ValueError("Duplicate source episode within a direction")
        seen.add(identity)
        if not case["eligible"]:
            continue
        if not math.isfinite(case["delta"]) or case["delta"] != case["handoff_return"] - case["continue_return"]:
            raise ValueError("Invalid paired handoff difference")
        for feature in ["all"] + settings["state_features"]:
            value = "all" if feature == "all" else case["features"][feature]
            groups[(case["source"], case["target"], feature, value)].append(case)
    output = []
    for (source, target, feature, value), rows in sorted(groups.items()):
        estimate = clustered_mean_ci([(r["source_episode"], r["delta"]) for r in rows],
                                     settings["bootstrap_seed"], settings["bootstrap_repetitions"], settings["alpha"])
        output.append(dict(source=source, target=target, feature=feature, value=value, episodes=len(rows),
            mean_delta=estimate["mean"], ci_low=estimate["ci_low"], ci_high=estimate["ci_high"],
            mean_continue_return=statistics.mean(r["continue_return"] for r in rows),
            mean_handoff_return=statistics.mean(r["handoff_return"] for r in rows),
            gains=sum(r["delta"] > 0 for r in rows), losses=sum(r["delta"] < 0 for r in rows),
            ties=sum(r["delta"] == 0 for r in rows),
            continue_immediate_life_loss_rate=statistics.mean(r["continue_immediate_life_loss"] for r in rows),
            handoff_immediate_life_loss_rate=statistics.mean(r["handoff_immediate_life_loss"] for r in rows),
            continue_immediate_termination_rate=statistics.mean(r["continue_immediate_termination"] for r in rows),
            handoff_immediate_termination_rate=statistics.mean(r["handoff_immediate_termination"] for r in rows),
            small_subgroup=len(rows) < settings["minimum_subgroup_episodes"],
            inference="pointwise exploratory; subgroup comparisons are observational"))
    return output


def episode_groups(path: Path, conditions: Sequence[str]) -> Iterable[List[Dict[str, Any]]]:
    """Retain one selected episode at a time, even for multi-GiB source logs."""
    tokens = ['"condition": "' + name + '"' for name in conditions]
    current, buffer = None, []
    with path.open() as stream:
        for line in stream:
            if not any(token in line for token in tokens):
                continue
            row = json.loads(line)
            if current is not None and current != row["episode_id"]:
                yield buffer
                buffer = []
            current = row["episode_id"]
            buffer.append(row)
    if buffer:
        yield buffer


def replay_episode(rows: Sequence[Dict[str, Any]], exp: Experiment, original: Any,
                   policies: Dict[str, TorchPolicy], settings: Dict[str, Any],
                   paired: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    context = rows[0]
    source = context["controllers"][0]
    source_episode = context.get("source_episode", "calibration:" + context["episode_id"])
    phase = "prefix" if paired else "full"
    steps = [r for r in rows if r["type"] == "step" and r["phase"] == phase]
    if not steps:
        raise ValueError("Saved episode has no replayable prefix")
    logged = {r["decision"]: r for r in rows if r["type"] == "observation" and r["phase"] in {phase, "handoff"}}
    samples = []
    env = ALEEnvironment(original, exp.game, context["seeds"]["environment"], exp.max_frames)
    verified_greedy = 0
    try:
        observation = env.reset()
        initial_lives = env.status()["lives"]

        def sample(decision: int, cohort: str) -> Dict[str, Any]:
            nonlocal verified_greedy
            actions = {name: policy.greedy(observation) for name, policy in policies.items()}
            digest = observation_hash(observation)
            saved = logged.get(decision)
            if saved is not None:
                if digest != saved["observation_sha256"] or any(actions[a] != saved["greedy_actions"][a] for a in actions):
                    raise ValueError("Checkpoint replay disagrees with saved greedy actions or observation")
                verified_greedy += 1
            a, b = settings["agents"]
            result = dict(cohort=cohort, source=source, source_episode=source_episode, decision=decision,
                          greedy_actions=actions, disagree=actions[a] != actions[b], observation_sha256=digest,
                          verified_logged_greedy=saved is not None)
            samples.append(result)
            return actions

        done = False
        for index, row in enumerate(steps):
            if index != row["decision"] or done:
                raise ValueError("Replay trace is not contiguous")
            if index % settings["prefix_observation_stride"] == 0:
                sample(index, "handoff-prefix" if paired else "solo-calibration")
            observation, reward, done, _ = env.step(row["action"])
            status = env.status()
            if (observation_hash(observation) != row["observation_sha256"] or reward != row["reward"]
                    or done != row["done"] or any(status[k] != row[k] for k in ("lives", "frames"))):
                raise ValueError("Saved-action replay diverged in observations, rewards, or game state")
        case = dict(source=source, source_episode=source_episode, episode_id=context["episode_id"],
                    source_decisions=len(steps), verified_greedy_observations=verified_greedy,
                    replayed_decisions=len(steps), seeds=context["seeds"])
        if not paired:
            return samples, case
        eligibility = [r for r in rows if r["type"] == "eligibility"]
        if len(eligibility) != 1:
            raise ValueError("Missing or repeated eligibility record")
        case.update(target=context["controllers"][1], eligible=eligibility[0]["eligible"])
        if not case["eligible"]:
            if not done or len(steps) > exp.tau:
                raise ValueError("Ineligible prefix did not terminate by tau")
            return samples, case
        if done or len(steps) != exp.tau or exp.tau not in logged:
            raise ValueError("Eligible prefix does not reach the recorded handoff")
        actions = sample(exp.tau, "handoff")
        case["verified_greedy_observations"] = verified_greedy
        features = prehandoff_features(steps, initial_lives, actions, settings)
        import torch
        features["stack_static"] = "yes" if torch.equal(observation[:, 0], observation[:, -1]) else "no"
        features["stack_motion_mae"] = float((observation[:, 0].float() - observation[:, -1].float()).abs().mean().item())
        case["features"] = features
        outcomes = [r for r in rows if r["type"] == "paired"]
        if len(outcomes) != 1:
            raise ValueError("Missing or repeated paired outcome")
        outcome = outcomes[0]
        case.update({key: outcome[key] for key in ("delta", "continue_return", "handoff_return")})
        for branch in ("continue", "handoff"):
            continuation = [r for r in rows if r["type"] == "step" and r.get("branch") == branch]
            if (len(continuation) != outcome[branch + "_decisions"]
                    or sum(r["reward"] for r in continuation) != outcome[branch + "_return"]):
                raise ValueError("Paired outcome differs from its continuation steps")
            immediate = continuation[:settings["immediate_window"]]
            if not immediate:
                raise ValueError("An eligible handoff has no continuation")
            case[branch + "_immediate_life_loss"] = min(r["lives"] for r in immediate) < steps[-1]["lives"]
            case[branch + "_immediate_termination"] = any(r["done"] for r in immediate)
        return samples, case
    finally:
        env.close()


def run_analysis(args: Any) -> None:
    from .cli import revision, write_json
    settings = json.loads(args.settings.read_text())
    agents = settings["agents"]
    if agents != ["seed0", "seed2"] or settings["prefix_observation_stride"] < 1:
        raise ValueError("This exploratory analysis requires seed0/seed2 and a positive sampling interval")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    status: Dict[str, Any] = dict(status="running", role="exploratory", settings_sha256=file_hash(args.settings), project=revision())
    write_json(args.output / "run.json", status)
    try:
        main_manifest, _, _ = read_audited_paired_run(args.directional_run, args.directional_config,
            args.directional_plan, args.manifest, args.validation, False)
        calibration_manifest, _ = audit_run(args.calibration_run)
        entries = load_checkpoints(args.manifest)
        selected = {a: entries[a] for a in agents}
        if (len({e.training_seed for e in selected.values()}) != 2
                or any(e.copy_of or e.game != "Breakout" or e.algorithm != "DQN" or e.protocol != "modern" for e in selected.values())):
            raise ValueError("Diagnostics require two independent modern DQN Breakout checkpoints")
        validation = json.loads(args.validation.read_text())
        for manifest in (main_manifest, calibration_manifest):
            if (manifest["environment"] != validation["environment"]
                    or manifest["upstream_source_hashes"] != validation["upstream_source_hashes"]
                    or any(manifest["checkpoint_hashes"].get(a) != selected[a].sha256 for a in agents)):
                raise ValueError("Input environment or checkpoint identities differ")
        dependencies = dependency_report()
        if not dependencies["compatible"] or dependencies["installed"] != validation["dependencies"]["installed"]:
            raise ValueError("Use the validated original-version Linux environment")
        original = load_upstream(args.upstream)
        import torch
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        probe = ALEEnvironment(original, "Breakout", 123)
        try:
            environment = probe.metadata()
            if environment != validation["environment"] or environment["action_mapping"] != {"0": 0, "1": 1, "2": 3, "3": 4}:
                raise ValueError("Current ROM or Breakout action mapping differs from validation")
            policies = {a: TorchPolicy(original, selected[a], 4) for a in agents}
        finally:
            probe.close()
        experiments = {"solo-calibration": Experiment.from_dict(calibration_manifest["configuration"]),
                       "handoff": Experiment.from_dict(main_manifest["configuration"])}
        if experiments["solo-calibration"].split != "calibration" or experiments["handoff"].split != "final":
            raise ValueError("Keep original solo calibration and final handoff cohorts separate")
        samples, cases, replayed, checked, counts = [], [], 0, 0, {}
        with (args.output / "action-samples.jsonl").open("x") as sample_stream, (args.output / "handoff-cases.jsonl").open("x") as case_stream:
            for cohort, directory in (("solo-calibration", args.calibration_run), ("handoff", args.directional_run)):
                exp = experiments[cohort]
                if cohort == "solo-calibration":
                    conditions = [c.name for c in exp.conditions if c.kind == "solo" and c.agents[0] in agents]
                else:
                    conditions = [c.name for c in exp.conditions if c.kind == "paired" and set(c.agents) == set(agents)]
                if len(conditions) != 2:
                    raise ValueError("Require both selected solo policies or both handoff directions")
                counts[cohort] = 0
                for rows in episode_groups(directory / "records.jsonl", conditions):
                    if time.monotonic() - started > args.max_seconds:
                        raise RuntimeError("Diagnostic replay runtime budget exceeded")
                    observations, case = replay_episode(rows, exp, original, policies, settings, cohort == "handoff")
                    samples.extend(observations)
                    for row in observations:
                        sample_stream.write(json.dumps(row, sort_keys=True) + "\n")
                    if cohort == "handoff":
                        cases.append(case)
                        case_stream.write(json.dumps(case, sort_keys=True) + "\n")
                    replayed += case["replayed_decisions"]
                    checked += case["verified_greedy_observations"]
                    counts[cohort] += 1
                    if counts[cohort] % 10 == 0:
                        print(json.dumps({"cohort": cohort, "verified_episodes": counts[cohort]}), flush=True)
                if counts[cohort] != len(exp.seeds) * 2:
                    raise ValueError("Replayed episode count differs from the planned input cohort")
        disagreement = disagreement_summary(samples, settings)
        subgroups = state_summary(cases, settings)
        write_json(args.output / "disagreement.json", disagreement)
        write_tables(subgroups, args.output)
        write_json(args.output / "settings.json", settings)
        status.update(status="postprocessing", elapsed_seconds=time.monotonic() - started, replayed_decisions=replayed,
            verified_logged_greedy_observations=checked, verified_episodes=counts, eligible_handoffs=sum(c["eligible"] for c in cases),
            checkpoints={a: e.sha256 for a, e in selected.items()}, environment=environment, dependencies=dependencies,
            input_records_sha256=dict(directional=main_manifest["records_sha256"], calibration=calibration_manifest["records_sha256"]),
            settings=settings, interval_scope="pointwise exploratory; many correlated subgroups; no multiplicity adjustment",
            limitation="action disagreement and subgroup effects depend on the source-state distribution and do not establish a mechanism")
        write_json(args.output / "run.json", status)
        plot_results(disagreement, subgroups, args.output)
        export_examples(args.output, args.directional_run, args.upstream)
        branch_behavior(args.output, args.directional_run)
        status.update(status="complete", elapsed_seconds=time.monotonic() - started)
        write_json(args.output / "run.json", status)
        names = ("action-samples.jsonl", "handoff-cases.jsonl", "disagreement.json", "summary.json", "settings.json", "run.json",
                 "branch-behavior.json", "branch-events.jsonl")
        write_json(args.output / "bundle.json", {"files_sha256": {name: file_hash(args.output / name) for name in names}})
        print(json.dumps({"output": str(args.output), "eligible_handoffs": status["eligible_handoffs"],
                          "replayed_decisions": replayed, "verified_logged_greedy": checked}, indent=2))
    except BaseException as error:
        status.update(status="failed", error=str(error), elapsed_seconds=time.monotonic() - started)
        write_json(args.output / "run.json", status)
        raise


def reproduce_summary(directory: Path) -> Dict[str, Any]:
    """Recompute exploratory statistics; original ALE replay is a separate audit."""
    names = {"action-samples.jsonl", "handoff-cases.jsonl", "disagreement.json", "summary.json", "settings.json", "run.json"}
    bundle = json.loads((directory / "bundle.json").read_text())
    behavior_files = {"branch-behavior.json", "branch-events.jsonl"}
    if set(bundle["files_sha256"]) not in (names, names | behavior_files):
        raise ValueError("Incomplete diagnostic bundle")
    for name, expected in bundle["files_sha256"].items():
        if file_hash(directory / name) != expected:
            raise ValueError(f"Diagnostic bundle changed: {name}")
    run = json.loads((directory / "run.json").read_text())
    settings = json.loads((directory / "settings.json").read_text())
    if run["status"] != "complete" or run["settings"] != settings:
        raise ValueError("Diagnostic run incomplete or settings changed")
    samples = [json.loads(line) for line in (directory / "action-samples.jsonl").read_text().splitlines()]
    cases = [json.loads(line) for line in (directory / "handoff-cases.jsonl").read_text().splitlines()]
    disagreement = disagreement_summary(samples, settings)
    subgroups = state_summary(cases, settings)
    if (disagreement != json.loads((directory / "disagreement.json").read_text())
            or subgroups != json.loads((directory / "summary.json").read_text())):
        raise ValueError("Recomputed disagreement or subgroup statistics differ")
    if behavior_files <= set(bundle["files_sha256"]):
        details = [json.loads(line) for line in (directory / "branch-events.jsonl").read_text().splitlines()]
        if summarize_behavior(details) != json.loads((directory / "branch-behavior.json").read_text()):
            raise ValueError("Recomputed behavioral trace summary differs")
    return dict(numerical_reproduction="passed", eligible_handoffs=sum(c["eligible"] for c in cases),
                caveat="Does not repeat the original emulator and checkpoint replay audit")


def plot_results(disagreement: Sequence[Dict[str, Any]], subgroups: Sequence[Dict[str, Any]], output: Path) -> None:
    import os
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, source in zip(axes, ("seed0", "seed2")):
        row = next(r for r in disagreement if r["cohort"] == "solo-calibration" and r["source"] == source)
        matrix = np.array(row["confusion_counts"])
        ax.imshow(matrix / matrix.sum(), cmap="Blues", vmin=0, vmax=1)
        ax.set(xticks=range(4), yticks=range(4), xticklabels=ACTION_NAMES, yticklabels=ACTION_NAMES,
               xlabel="Seed 2 greedy action", ylabel="Seed 0 greedy action",
               title=f"States from {source} solo play\nDisagreement {row['disagreement_rate']:.1%}")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                        color="white" if matrix[i, j] > 0.55 * matrix.sum() else "black")
    fig.suptitle("Greedy actions on identical observations (sample counts)")
    for suffix in ("png", "pdf"):
        fig.savefig(output / ("action-disagreement." + suffix), dpi=180)
    plt.close(fig)
    for source, target in (("seed0", "seed2"), ("seed2", "seed0")):
        selected = [r for r in subgroups if r["source"] == source and r["target"] == target and r["feature"] != "all"]
        labels = [f"{r['feature']}: {r['value']} (n={r['episodes']})" for r in selected]
        fig, ax = plt.subplots(figsize=(9, max(5, 0.32 * len(labels))), constrained_layout=True)
        for index, row in enumerate(selected):
            color = "gray" if row["small_subgroup"] else "tab:blue"
            ax.plot(row["mean_delta"], index, "o", color=color)
            if row["ci_low"] is not None:
                ax.hlines(index, row["ci_low"], row["ci_high"], color=color)
        ax.axvline(0, color="black", linestyle=":")
        ax.set(yticks=range(len(labels)), yticklabels=labels, xlabel="Handoff minus continuing return (points)",
               title=f"{source} → {target}: pre-handoff state strata\nExploratory pointwise 95% intervals; gray n<10")
        ax.invert_yaxis()
        for suffix in ("png", "pdf"):
            fig.savefig(output / (f"{source}-{target}-state-effects." + suffix), dpi=180)
        plt.close(fig)


def export_examples(directory: Path, directional_run: Path, upstream: Path) -> None:
    """Illustrations selected by pre-handoff state, never by continuation return."""
    cases = [json.loads(line) for line in (directory / "handoff-cases.jsonl").read_text().splitlines()]
    predicates = {
        "seed0-static": lambda c: c["source"] == "seed0" and c["features"]["stack_static"] == "yes"
            and c["features"]["greedy_actions"] == {"seed0": 2, "seed2": 3},
        "seed2-recent-reward": lambda c: c["source"] == "seed2" and c["features"]["reward_drought"] == "0-9"
            and c["features"]["prefix_reward"] == "50-99",
    }
    selected = {}
    for label, predicate in predicates.items():
        candidates = [c for c in cases if c["eligible"] and predicate(c)]
        if candidates:
            selected[label] = min(candidates, key=lambda c: c["episode_id"])
    manifest = json.loads((directional_run / "run.json").read_text())
    run = json.loads((directory / "run.json").read_text())
    if manifest["records_sha256"] != run["input_records_sha256"]["directional"]:
        raise ValueError("Example source differs from the analyzed handoff run")
    tokens = {c["episode_id"]: '"episode_id": "' + c["episode_id"] + '"' for c in selected.values()}
    prefixes: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with (directional_run / "records.jsonl").open() as stream:
        for line in stream:
            if '"phase": "prefix"' not in line or not any(token in line for token in tokens.values()):
                continue
            row = json.loads(line)
            if row["type"] == "step":
                prefixes[row["episode_id"]].append(row)
    original = load_upstream(upstream)
    from PIL import Image
    evidence = []
    for label, case in selected.items():
        env = ALEEnvironment(original, "Breakout", case["seeds"]["environment"])
        try:
            if env.metadata() != manifest["environment"]:
                raise ValueError("Example environment differs")
            env.reset()
            prefix = prefixes[case["episode_id"]]
            if len(prefix) != case["source_decisions"]:
                raise ValueError("Incomplete example prefix")
            for row in prefix:
                observation, reward, done, _ = env.step(row["action"])
                if observation_hash(observation) != row["observation_sha256"] or reward != row["reward"] or done:
                    raise ValueError("Example replay diverged")
            Image.fromarray(env.rgb()).save(directory / (label + ".png"))
            evidence.append(dict(label=label, filename=label + ".png", episode_id=case["episode_id"],
                                 features=case["features"], selection="first episode ID satisfying the stated pre-handoff feature filter; no delta used"))
        finally:
            env.close()
    (directory / "examples.json").write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")


def branch_behavior(directory: Path, directional_run: Path) -> List[Dict[str, Any]]:
    """Secondary descriptive trace check prompted by the observed stasis pattern."""
    provenance = json.loads((directory / "run.json").read_text())
    if file_hash(directional_run / "records.jsonl") != provenance["input_records_sha256"]["directional"]:
        raise ValueError("Behavior traces differ from the audited handoff input")
    cases = {r["episode_id"]: r for r in (json.loads(line) for line in
             (directory / "handoff-cases.jsonl").read_text().splitlines()) if r["eligible"]}
    events: Dict[Tuple[str, str], Dict[str, Any]] = {}
    with (directional_run / "records.jsonl").open() as stream:
        for line in stream:
            if '"phase": "continuation"' not in line or '"type": "step"' not in line:
                continue
            if not any('"condition": "paired-' + source + '-' + target + '"' in line
                       for source, target in (("seed0", "seed2"), ("seed2", "seed0"))):
                continue
            row = json.loads(line)
            if row["episode_id"] not in cases:
                raise ValueError("Unexpected behavior trace episode")
            key = (row["episode_id"], row["branch"])
            event = events.setdefault(key, dict(first_fire=None, first_reward=None, decisions=0))
            offset = row["decision"] - row["tau"] + 1
            if offset != event["decisions"] + 1:
                raise ValueError("Non-contiguous behavior trace")
            event["decisions"] = offset
            if row["action"] == 1 and event["first_fire"] is None:
                event["first_fire"] = offset
            if row["reward"] > 0 and event["first_reward"] is None:
                event["first_reward"] = offset
    details = []
    for identity, case in cases.items():
        context = "zero-prefix-reward-and-static" if (case["features"]["prefix_reward_value"] == 0
                  and case["features"]["stack_static"] == "yes") else "other"
        detail = dict(episode_id=identity, source=case["source"], target=case["target"], context=context,
                      delta=case["delta"], continue_return=case["continue_return"], handoff_return=case["handoff_return"])
        for branch in ("continue", "handoff"):
            if (identity, branch) not in events:
                raise ValueError("Missing behavior continuation")
            detail[branch] = events[(identity, branch)]
        details.append(detail)
    summary = summarize_behavior(details)
    (directory / "branch-behavior.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (directory / "branch-events.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in details))
    return summary


def summarize_behavior(details: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in details:
        groups[(row["source"], row["target"], row["context"])].append(row)
    summary = []
    for (source, target, context), rows in sorted(groups.items()):
        result = dict(source=source, target=target, context=context, episodes=len(rows),
                      mean_delta=statistics.mean(r["delta"] for r in rows),
                      mean_continue_return=statistics.mean(r["continue_return"] for r in rows),
                      mean_handoff_return=statistics.mean(r["handoff_return"] for r in rows),
                      gains=sum(r["delta"] > 0 for r in rows), losses=sum(r["delta"] < 0 for r in rows),
                      role="secondary descriptive trace check; state filter chosen after exploratory results")
        for branch in ("continue", "handoff"):
            for event_name in ("fire", "reward"):
                observed = [r[branch]["first_" + event_name] for r in rows if r[branch]["first_" + event_name] is not None]
                result[f"{branch}_{event_name}_within_100"] = sum(x <= 100 for x in observed)
                result[f"{branch}_{event_name}_observed"] = len(observed)
                result[f"{branch}_{event_name}_median_if_observed"] = statistics.median(observed) if observed else None
        summary.append(result)
    return summary
