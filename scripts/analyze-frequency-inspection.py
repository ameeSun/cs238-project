"""Portable exploratory summaries; episode and orientation clustering is explicit."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np


CONDITIONS = ["seed0", "seed2", "periodic-1", "periodic-10", "periodic-100", "periodic-1000"]


def loss_exposure(array, interval):
    decisions = array[:, 0].astype(int)
    losses = np.zeros(len(array), dtype=bool)
    losses[np.flatnonzero(np.diff(array[:, 5]) < 0)] = True
    losses[-1] = True  # All source episodes terminate after losing the fifth life.
    eligible = decisions >= interval
    recent = eligible & (decisions % interval < 10)
    other = eligible & ~recent
    return dict(recent_decisions=int(recent.sum()), other_decisions=int(other.sum()),
                recent_losses=int(losses[recent].sum()), other_losses=int(losses[other].sum()))


def enrich(rows, source):
    """Use the visible center when the nominal 16-pixel paddle meets a wall."""
    for row in rows:
        array = np.load(source / "telemetry" / (row["episode_id"].replace(":", "_") + ".npz"))["rows"]
        centers = (np.maximum(8, array[:, 3]-8) + np.minimum(152, array[:, 3]+8)) / 2
        for event in row["approaches"]:
            i = event["start_decision"]
            event["initial_gap"] = float(abs(array[i, 1]+1-centers[i]))
            event["large_gap"] = event["initial_gap"] > 24
        active = array[:, 4] > 0
        row["above_bricks_percent"] = float(100*np.sum(active & (array[:, 2] < 57))/active.sum())
        row["positive_reward_decisions"] = int(np.sum(array[:, 7] > 0))
        row["total_positive_rewards"] = float(array[array[:, 7] > 0, 7].sum())
        row["loss_decisions"] = (np.flatnonzero(np.diff(array[:, 5]) < 0)+1).tolist() + [row["decisions"]]
        row["first_life_return"] = float(array[:row["loss_decisions"][0], 7].sum())
        if row["condition"] in {"periodic-100", "periodic-1000"}:
            row["loss_exposure"] = loss_exposure(array, int(row["condition"].split("-")[1]))
    return rows


def metrics(row):
    resolved = [e for e in row["approaches"] if e["outcome"] != "censored"]
    large = [e for e in resolved if e["large_gap"]]
    def ratio(a, b):
        return 100 * a / b if b else float("nan")
    return dict(return_=row["return_"], decisions=row["decisions"],
                points_per_100_decisions=ratio(row["return_"], row["decisions"]),
                reversals_per_100_active_decisions=ratio(row["reversals"], row["active_decisions"]),
                moving_percent=ratio(row["movement_samples"], row["active_decisions"]),
                rebound_percent=ratio(sum(e["outcome"] == "rebound" for e in resolved), len(resolved)),
                large_gap_rebound_percent=ratio(sum(e["outcome"] == "rebound" for e in large), len(large)),
                action_disagreement_percent=ratio(row["greedy_disagreements"], row["greedy_samples"]),
                movement_disagreement_percent=ratio(row["movement_disagreements"], row["greedy_samples"]),
                forced_serve_decisions=row["forced_serve_decisions"],
                above_bricks_percent=row["above_bricks_percent"],
                first_life_return=row["first_life_return"],
                approaches=len(row["approaches"]))


def summarize(rows, settings):
    seeds = sorted({r["seed"] for r in rows})
    if seeds != list(range(settings.get("seed_min", 70000), settings.get("seed_max", 70099)+1)) or len(rows) != len(seeds)*10:
        raise ValueError("Requires the complete balanced inspection subset")
    rng = np.random.default_rng(settings["bootstrap_seed"])
    indices = rng.integers(0, len(seeds), (settings["bootstrap_repetitions"], len(seeds)))
    values, summary = {}, {}
    for condition in CONDITIONS:
        subset = [r for r in rows if r["condition"] == condition]
        expected_orientations = {False} if condition.startswith("seed") else {False, True}
        if any({r["reversed"] for r in subset if r["seed"] == seed} != expected_orientations
               or sum(r["seed"] == seed for r in subset) != len(expected_orientations) for seed in seeds):
            raise ValueError("Missing or duplicated seed/orientation block")
        m = [(r["seed"], metrics(r)) for r in subset]
        values[condition], summary[condition] = {}, {}
        for name in m[0][1]:
            x = np.array([np.mean([v[name] for s, v in m if s == seed]) for seed in seeds])
            values[condition][name] = x
            valid = np.isfinite(x)
            # Missing denominators stay missing; never silently impute a zero rate.
            boot = np.nanmean(x[indices], axis=1)
            lo, hi = np.quantile(boot, [.025, .975])
            summary[condition][name] = dict(mean=float(np.nanmean(x)), ci_low=float(lo), ci_high=float(hi),
                                            seed_blocks=int(valid.sum()))
    contrasts = {}
    for condition in CONDITIONS[2:]:
        contrasts[condition] = {}
        for name in values[condition]:
            delta = values[condition][name] - (values["seed0"][name] + values["seed2"][name]) / 2
            lo, hi = np.quantile(np.nanmean(delta[indices], axis=1), [.025, .975])
            contrasts[condition][name] = dict(mean=float(np.nanmean(delta)), ci_low=float(lo), ci_high=float(hi),
                                             seed_blocks=int(np.isfinite(delta).sum()))
    timing = {}
    for condition in ("periodic-100", "periodic-1000"):
        subset = [r for r in rows if r["condition"] == condition]
        if not all("loss_exposure" in r for r in subset):
            continue
        arrays = {key: np.array([sum(r["loss_exposure"][key] for r in subset if r["seed"] == seed) for seed in seeds])
                  for key in ("recent_decisions", "other_decisions", "recent_losses", "other_losses")}
        rates = {}
        boot_rates = {}
        for group in ("recent", "other"):
            exposure, losses = arrays[group+"_decisions"], arrays[group+"_losses"]
            boot = 1000*losses[indices].sum(axis=1)/exposure[indices].sum(axis=1)
            boot_rates[group] = boot
            lo, hi = np.quantile(boot, [.025, .975])
            rates[group] = dict(exposure_decisions=int(exposure.sum()), losses=int(losses.sum()),
                                losses_per_1000_decisions=float(1000*losses.sum()/exposure.sum()),
                                ci_low=float(lo), ci_high=float(hi))
        lo, hi = np.quantile(boot_rates["recent"]-boot_rates["other"], [.025, .975])
        rates["recent_minus_other_ci"] = [float(lo), float(hi)]
        timing[condition] = rates
    return dict(summary=summary, contrasts_with_descriptive_solo_mean=contrasts, handoff_timing=timing,
                audit=dict(episodes=len(rows), verified_decisions=sum(r["verified_decisions"] for r in rows),
                           nominal_center_pixel_probe=dict(checks=sum(r["paddle_pixel_checks"] for r in rows),
                               matches=sum(r["paddle_pixel_matches"] for r in rows),
                               interpretation="Debug only: min/max red pixels can include a ball, and visible center differs at walls. Use pixel-validation.json for the clipped expected-paddle check."),
                           policy_samples=sum(r["greedy_samples"] for r in rows),
                           life_losses=sorted({r["life_losses"] for r in rows}),
                           censored_approaches=sum(e["outcome"] == "censored" for r in rows for e in r["approaches"])),
                interval_interpretation="Pointwise 95% exploratory intervals; no multiplicity correction; environment-seed blocks; orientations averaged within block")


def plot(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    labels = ["Solo 0", "Solo 2", "K=1", "K=10", "K=100", "K=1000"]
    for ax, metric, title in zip(axes.flat,
            ["decisions", "reversals_per_100_active_decisions", "large_gap_rebound_percent", "movement_disagreement_percent"],
            ["Episode duration (decisions)", "Paddle direction reversals / 100 active decisions",
             "Rebounds on large-gap approaches (%)", "Different greedy movement categories (%)"]):
        stats = [report["summary"][c][metric] for c in CONDITIONS]
        means = np.array([s["mean"] for s in stats])
        ax.errorbar(range(6), means,
                    yerr=[means - np.array([s["ci_low"] for s in stats]), np.array([s["ci_high"] for s in stats]) - means],
                    fmt="o", capsize=4, color="#246b9e")
        ax.set_xticks(range(6), labels, rotation=20)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=.2)
    fig.suptitle("Existing Breakout trajectories: exploratory diagnostics\nPointwise 95% intervals; paired environment-seed blocks", fontsize=12)
    for ext in ("png", "pdf"):
        fig.savefig(output / ("trajectory-diagnostics." + ext), dpi=160)
    plt.close(fig)


def examples(rows, source, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    selected = []
    fig, axes = plt.subplots(2, 2, figsize=(12, 6), constrained_layout=True)
    for col, condition in enumerate(("periodic-1", "periodic-100")):
        candidates = sorted([r for r in rows if r["condition"] == condition and not r["reversed"]],
                            key=lambda r: (r["return_"], r["seed"]))
        row = candidates[(len(candidates)-1)//2]
        telemetry = np.load(source / "telemetry" / (row["episode_id"].replace(":", "_") + ".npz"))["rows"]
        for line, outcome in enumerate(("rebound", "life_loss")):
            events = [e for e in row["approaches"] if e["outcome"] == outcome and e["start_decision"] >= 100
                      and (outcome != "rebound" or e["large_gap"])]
            ax = axes[line, col]
            if not events:
                ax.text(.2, .5, "No qualifying event", transform=ax.transAxes)
                continue
            event = events[0]
            start, end = max(0, event["start_decision"]-8), event["end_decision"]
            chunk = telemetry[(telemetry[:, 0] >= start) & (telemetry[:, 0] <= end)]
            active = chunk[:, 4] > 0
            ax.plot(chunk[active, 0], chunk[active, 1]+1, label="Ball center x", color="#246b9e")
            centers = (np.maximum(8, chunk[:, 3]-8) + np.minimum(152, chunk[:, 3]+8)) / 2
            ax.plot(chunk[:, 0], centers, label="Paddle center x", color="#cc651c")
            ax.axvline(event["start_decision"], color="gray", linestyle=":")
            ax.set_title(f"{condition}, seed {row['seed']}: {outcome}", fontsize=10)
            ax.set_xlabel("Recorded decision")
            ax.set_ylabel("Screen x (pixels)")
            ax.legend(fontsize=8)
            selected.append(dict(episode_id=row["episode_id"], return_=row["return_"], event=event))
    fig.suptitle("Illustrations: lower-median-return episode, seed 0 starts; first qualifying event after decision 100", fontsize=10)
    fig.savefig(output / "example-trajectories.png", dpi=160)
    plt.close(fig)
    (output / "examples.json").write_text(json.dumps(selected, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/breakout-frequency-inspection-verified"))
    parser.add_argument("--output", type=Path, default=Path("data/breakout-frequency-inspection"))
    args = parser.parse_args()
    rows = [json.loads(line) for line in (args.source / "episodes.jsonl").read_text().splitlines()]
    replay = json.loads((args.source / "replay.json").read_text())
    if (args.source / "telemetry").exists():
        rows = enrich(rows, args.source)
    report = summarize(rows, replay["settings"])
    parent = Path("data/breakout-serve-frequency-final")
    original_rows = [json.loads(line) for line in (parent / "episodes.jsonl").read_text().splitlines()]
    identity = lambda r: (r["episode_id"], r["return_"], r["decisions"])
    if sorted(map(identity, original_rows)) != sorted(map(identity, rows)):
        raise ValueError("Inspection cohort does not reproduce every original episode")
    report["source_run_sha256"] = hashlib.sha256((parent / "run.json").read_bytes()).hexdigest()
    report["analysis_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report["geometry"] = "RAM nominal paddle x is clipped to visible playfield [8,152); initial-gap events use this clipped center. Above-bricks means active ball top y<57, a position proxy, not a verified tunnel detector."
    args.output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.source / "replay.json", args.output / "replay.json")
    (args.output / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    report["episodes_sha256"] = hashlib.sha256((args.output / "episodes.jsonl").read_bytes()).hexdigest()
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plot(report, args.output)
    if (args.source / "telemetry").exists():
        examples(rows, args.source, args.output)
    print(json.dumps(report["audit"], indent=2))


if __name__ == "__main__":
    main()
