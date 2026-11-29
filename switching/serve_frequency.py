"""Full-game periodic switching with the equivalence study's common serve rule."""

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from . import analysis
from .cli import revision, runtime, write_json
from .config import Experiment
from .equivalence_study import serve_action
from .frequency import audit_run, frequency_layout, frequency_statistics
from .policies import ALEEnvironment, dependency_report
from .runner import EvaluationRunner, JsonlSink
from .study import file_hash


RULE = "breakout-ram101-zero-force-FIRE-v1; counts as ordinary scheduled decision; no exploration draw"


class Binding:
    environment: Any = None


class ServingPolicy:
    def __init__(self, policy: Any, binding: Binding) -> None:
        self.policy, self.binding = policy, binding

    def act(self, observation: Any, epsilon: float) -> int:
        if self.binding.environment is None:
            raise RuntimeError("Serving policy has no active environment")
        return serve_action(self.binding.environment, observation, self.policy, epsilon)[0]

    def greedy(self, observation: Any) -> int:
        return int(self.policy.greedy(observation))


class ServingEnvironment(ALEEnvironment):
    def reset(self) -> Any:
        self.forced_decisions = 0
        self.last_step: Dict[str, Any] = {}
        return super().reset()

    def step(self, action: int) -> Any:
        y = int(self.wrapped.ale.getRAM()[101])
        forced = y == 0
        if forced and action != 1:
            raise RuntimeError("Automatic serving rule was bypassed")
        self.last_step = dict(ball_ram_y_before=y, forced_serve=forced, policy_queried=not forced)
        result = super().step(action)
        self.forced_decisions += int(forced)
        return result


class ServingSink:
    def __init__(self, downstream: Any, binding: Binding) -> None:
        self.downstream, self.binding = downstream, binding

    def emit(self, record: Dict[str, Any]) -> None:
        row = dict(record, serve_rule=RULE)
        env = self.binding.environment
        if row["type"] == "step":
            row.update(env.last_step)
        elif row["type"] == "episode":
            row.update(forced_serve_decisions=env.forced_decisions,
                       policy_decisions=env.decisions - env.forced_decisions)
        self.downstream.emit(row)


def freeze(config_path: Path, output: Path, pilot: Any = None) -> None:
    if output.exists():
        raise FileExistsError("Choose a new frozen-plan path")
    config = json.loads(config_path.read_text())
    exp = Experiment.from_dict(config["experiment"])
    frequency_layout(exp, config["analysis"])
    if (exp.game != "Breakout" or exp.epsilon != .001 or exp.max_frames != 108000
            or not exp.trace or exp.observation_stride or config["serve_rule"] != RULE
            or len(exp.seeds) != (2 if exp.split == "pilot" else 100)
            or [s.environment for s in exp.seeds] != list(range(69000 if exp.split == "pilot" else 70000,
                                                               69002 if exp.split == "pilot" else 70100))):
        raise ValueError("Configuration differs from the fixed serve-controlled protocol")
    files = list(Path("switching").glob("*.py")) + [config_path, Path("configs/checkpoints.json"),
        Path("docs/breakout-validation-replay.json"), Path("docs/breakout-serve-frequency-protocol.md")]
    if exp.split == "final":
        if pilot is None:
            raise ValueError("Primary freeze requires audited serve-controlled pilot evidence")
        evidence = json.loads(Path(pilot).read_text())
        if (not evidence["passed"] or evidence["exact_copy_episodes"] != 8
                or evidence["complete_episodes"] != 28 or evidence["serve_rule"] != RULE
                or not all(evidence["long_interval_handoffs"].values())):
            raise ValueError("Pilot did not pass the complete serve-controlled grid")
        files.append(Path(pilot))
    write_json(output, dict(created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        config_path=str(config_path), configuration=config,
        files_sha256={str(p): file_hash(p) for p in sorted(files)}, project=revision(),
        population="two independently trained policies with similar observed active-play performance; equivalence not established",
        registration="locally hash-frozen before pilot/primary collection, not externally registered"))


def load_plan(path: Path) -> Dict[str, Any]:
    plan = json.loads(path.read_text())
    for name, expected in plan["files_sha256"].items():
        if file_hash(Path(name)) != expected:
            raise ValueError("Frozen serve-frequency input changed: " + name)
    if json.loads(Path(plan["config_path"]).read_text()) != plan["configuration"]:
        raise ValueError("Frozen configuration changed")
    return plan


def audit_serves(directory: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    manifest, episodes = audit_run(directory)
    if manifest["serve_rule"] != RULE:
        raise ValueError("Run uses a different serve policy")
    forced_counts: Dict[str, int] = {}
    counts: Dict[str, int] = {}
    previous: Dict[str, Dict[str, Any]] = {}
    with (directory / "records.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            identity = row["episode_id"]
            if row.get("serve_rule") != RULE:
                raise ValueError("Trace lacks the standardized serve rule")
            if row["type"] == "step":
                forced = row["ball_ram_y_before"] == 0
                before = previous.get(identity)
                if (row["forced_serve"] != forced or row["policy_queried"] != (not forced)
                        or (forced and row["action"] != 1) or row["action"] not in (0, 1, 2, 3)
                        or (before is not None and (not 0 < row["frames"] - before["frames"] <= 4
                                                  or row["lives"] > before["lives"]))):
                    raise ValueError("Incorrect serving action, policy query, or episode clock")
                forced_counts[identity] = forced_counts.get(identity, 0) + int(forced)
                counts[identity] = counts.get(identity, 0) + 1
                previous[identity] = row
            elif row["type"] == "episode":
                if (row["forced_serve_decisions"] != forced_counts[identity]
                        or row["policy_decisions"] != counts[identity] - forced_counts[identity]
                        or row["frames"] != previous[identity]["frames"] or row["lives"] != previous[identity]["lives"]):
                    raise ValueError("Serve summaries or final counters differ from complete traces")
    manifest["serve_audit"] = dict(passed=True, serve_rule=RULE, forced_decisions=sum(forced_counts.values()))
    return manifest, episodes


def run(plan_path: Path, output: Path) -> None:
    plan = load_plan(plan_path)
    config = plan["configuration"]
    exp = Experiment.from_dict(config["experiment"])
    args = argparse.Namespace(manifest=Path("configs/checkpoints.json"), upstream=Path("third_party/atari-agents"))
    original, entries, policies, environment = runtime(args, exp)
    if (not dependency_report()["compatible"]
            or environment != json.loads(Path("docs/breakout-validation-replay.json").read_text())["environment"]):
        raise ValueError("Use the pinned real-ALE validated runtime")
    output.mkdir(parents=True, exist_ok=False)
    hashes = {name: entries[name].sha256 for name in policies}
    checkpoint_set = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    environment_hash = hashlib.sha256(json.dumps(environment, sort_keys=True).encode()).hexdigest()
    manifest: Dict[str, Any] = dict(status="running", configuration=asdict(exp), configuration_sha256=exp.digest(),
        checkpoint_hashes=hashes, checkpoint_set_sha256=checkpoint_set, environment=environment,
        environment_sha256=environment_hash, dependencies=dependency_report(), project=revision(),
        serve_rule=RULE, plan_sha256=file_hash(plan_path), study_configuration=config,
        started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    write_json(output / "run.json", manifest)
    binding = Binding()
    raw_sink = JsonlSink(output / "records.jsonl", max_bytes=config["max_bytes"], metadata=dict(
        checkpoint_hashes=hashes, checkpoint_set_sha256=checkpoint_set, environment_sha256=environment_hash))

    class ProgressSink(ServingSink):
        episodes = 0

        def emit(self, record: Dict[str, Any]) -> None:
            super().emit(record)
            if record["type"] == "episode":
                self.episodes += 1
                if self.episodes % 10 == 0:
                    print(json.dumps(dict(phase="rollouts", episodes=self.episodes)), flush=True)

    def factory(seed: int) -> Any:
        env = ServingEnvironment(original, exp.game, seed, exp.max_frames)
        binding.environment = env
        return env

    started = time.monotonic()
    try:
        summaries = EvaluationRunner(factory, {name: ServingPolicy(p, binding) for name, p in policies.items()},
            ProgressSink(raw_sink, binding), deadline=started + config["max_seconds"]).run(exp)
        raw_sink.close()
        manifest.update(status="complete", elapsed_seconds=time.monotonic() - started,
            full_episode_decisions=sum(r["decisions"] for r in summaries),
            records_sha256=file_hash(output / "records.jsonl"),
            completed_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    except BaseException as error:
        raw_sink.close()
        manifest.update(status="failed", error=str(error), elapsed_seconds=time.monotonic() - started)
        raise
    finally:
        write_json(output / "run.json", manifest)
    print(json.dumps(dict(phase="audit", status="started")), flush=True)
    analyzed, episodes = audit_serves(output)
    directory = output / "analysis"
    directory.mkdir()
    if exp.split == "pilot":
        report = dict(analyzed["fullgame_audit"], serve_rule=RULE,
            elapsed_seconds=manifest["elapsed_seconds"], decisions=manifest["full_episode_decisions"],
            decisions_per_second=manifest["full_episode_decisions"] / manifest["elapsed_seconds"],
            records_sha256=manifest["records_sha256"], serve_audit=analyzed["serve_audit"],
            projected_primary_seconds=manifest["elapsed_seconds"] * 1000 / 28,
            trace_bytes=(output / "records.jsonl").stat().st_size,
            long_interval_handoffs={source: any(r["interval"] == 1000 and r["controllers"] == [source, source + "-copy"]
                and r["handoffs"] > 0 for r in episodes) for source in ("seed0", "seed2")})
        write_json(directory / "pilot-evidence.json", report)
        print(json.dumps(report, indent=2), flush=True)
    else:
        result = frequency_statistics(episodes, exp, config["analysis"])
        result.update(serve_rule=RULE, fullgame_audit=analyzed["fullgame_audit"], serve_audit=analyzed["serve_audit"],
            plan_sha256=file_hash(plan_path), records_sha256=manifest["records_sha256"])
        write_json(directory / "frequency-report.json", result)
        analysis.write_tables(result["comparisons"], directory)
        summary = analysis.summarize(episodes, 2026, 20000, .05)
        write_json(directory / "return-summary.json", summary)
        print(json.dumps(dict(status="complete", family_size=12, episodes=len(episodes))), flush=True)
    (directory / "episodes.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in episodes))
    write_json(directory / "run.json", analyzed)
    write_json(directory / "analysis-settings.json", config["analysis"])
    write_json(directory / "frozen-plan.json", plan)
    names = sorted(p.name for p in directory.iterdir())
    write_json(directory / "bundle.json", dict(files_sha256={name: file_hash(directory / name) for name in names}))


def reproduce(directory: Path) -> None:
    bundle = json.loads((directory / "bundle.json").read_text())
    for name, expected in bundle["files_sha256"].items():
        if Path(name).name != name or file_hash(directory / name) != expected:
            raise ValueError("Portable bundle changed: " + name)
    manifest = json.loads((directory / "run.json").read_text())
    if manifest["serve_rule"] != RULE or not manifest["serve_audit"]["passed"]:
        raise ValueError("Require audited standardized-serve results")
    exp = Experiment.from_dict(manifest["configuration"])
    settings = json.loads((directory / "analysis-settings.json").read_text())
    episodes = analysis.read_records([directory / "episodes.jsonl"])
    result = frequency_statistics(episodes, exp, settings)
    saved = json.loads((directory / "frequency-report.json").read_text())
    if any(saved[k] != v for k, v in result.items()):
        raise ValueError("Recomputed switching contrasts differ")
    if analysis.summarize(episodes, 2026, 20000, .05) != json.loads((directory / "return-summary.json").read_text()):
        raise ValueError("Recomputed solo/switching return summaries differ")
    print(json.dumps(dict(numerical_reproduction="passed", family_size=12, episodes=len(episodes), repeats_emulator_audit=False)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "run", "reproduce", "plot"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.config, args.output, args.pilot)
    elif args.command == "run":
        run(args.plan, args.output)
    elif args.command == "reproduce":
        reproduce(args.output)
    else:
        plot(args.output)


def plot(directory: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = json.loads((directory / "return-summary.json").read_text())
    report = json.loads((directory / "frequency-report.json").read_text())
    selected = sorted([r for r in rows if r["schedule_kind"] == "periodic"], key=lambda r: r["interval"])
    fig, axes = plt.subplots(2, 1, figsize=(7, 7), sharex=True, constrained_layout=True)
    x = [r["interval"] for r in selected]
    axes[0].errorbar(x, [r["mean"] for r in selected],
        yerr=[[r["mean"] - r["ci_low"] for r in selected], [r["ci_high"] - r["mean"] for r in selected]],
        fmt="o-", capsize=4, label="Periodic switching, pointwise 95% CI")
    for r in rows:
        if r["schedule_kind"] == "solo":
            axes[0].axhline(r["mean"], linestyle="--", label=r["controllers"][0] + " solo")
    axes[0].set_ylabel("Full-game unclipped return")
    axes[0].set_title("Breakout with identical automatic serve handling")
    axes[0].legend(fontsize=8)
    contrasts = sorted([r for r in report["comparisons"] if r["baseline"] == "solo_mean_descriptive"], key=lambda r: r["interval"])
    axes[1].errorbar(x, [r["mean_delta"] for r in contrasts],
        yerr=[[r["mean_delta"]-r["family_ci_low"] for r in contrasts],
              [r["family_ci_high"]-r["mean_delta"] for r in contrasts]], fmt="o-", capsize=4)
    axes[1].axhline(0, color="black", linewidth=1)
    axes[1].set_ylabel("Switching − descriptive solo mean\n12-contrast adjusted intervals")
    axes[1].set_xlabel("Switch interval K (all agent decisions, including forced FIRE)")
    axes[1].set_xscale("log")
    axes[1].set_xticks(x, [str(k) for k in x])
    for ax in axes:
        ax.grid(alpha=.2)
    for suffix in ("png", "pdf"):
        fig.savefig(directory / ("serve-controlled-frequency." + suffix), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
