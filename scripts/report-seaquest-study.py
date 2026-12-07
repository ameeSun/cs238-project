"""Present the completed, frozen Seaquest estimates without selecting new tests."""

import argparse
import itertools
import json
from pathlib import Path


def interval(result, signed=False):
    if not result.get("estimable", True):
        return "Not estimable"
    mean = result.get("mean", result.get("mean_delta"))
    low = result.get("ci_low", result.get("family_ci_low"))
    high = result.get("ci_high", result.get("family_ci_high"))
    spec = "+.2f" if signed else ".2f"
    if result.get("episodes", 2) < 2:
        return f"{mean:{spec}} (one state; no informative interval)"
    return f"{mean:{spec}} [{low:{spec}}, {high:{spec}}]"


def evidence(result):
    if not result.get("estimable", True):
        return "Not estimable"
    if result.get("constant", False):
        return "Constant observed differences; bootstrap degeneracy"
    low = result.get("ci_low", result.get("family_ci_low"))
    high = result.get("ci_high", result.get("family_ci_high"))
    return "Decrease" if high < 0 else "Increase" if low > 0 else "Sign unresolved"


def figures(bundle, stats, config):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    agents = config["agents"]
    pairs = list(itertools.combinations(agents, 2))
    ks = config["intervals"]
    colors = dict(zip(agents, ("#2166ac", "#b35806", "#6a51a3")))
    summaries = stats["full_game"]["summaries"]

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(bundle / f"{name}.{ext}", dpi=180)
        plt.close(fig)

    def point(ax, x, mean, low, high, color, label=None, marker="o"):
        ax.vlines(x, low, high, color=color, linewidth=1.5)
        ax.plot(x, mean, marker=marker, color=color, label=label, linestyle="none", markersize=5)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True, constrained_layout=True)
    for ax, pair in zip(axes, pairs):
        scores = [summaries[f"periodic-{pair[0]}-{pair[1]}-K{k}"] for k in ks]
        ax.plot(ks, [s["mean"] for s in scores], color="#174c3c", linewidth=1)
        for i, (k, s) in enumerate(zip(ks, scores)):
            point(ax, k, s["mean"], s["ci_low"], s["ci_high"], "#174c3c", "Switching" if i == 0 else None)
        for a in pair:
            s = summaries["solo-" + a]
            ax.axhline(s["mean"], color=colors[a], linestyle="--", label=a + " solo")
            ax.axhspan(s["ci_low"], s["ci_high"], color=colors[a], alpha=.08)
        ax.set_xscale("log")
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.set_xlabel("Decisions between switches, K")
        ax.set_title(" / ".join(pair))
        ax.grid(axis="y", alpha=.2)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Mean unclipped full-episode return")
    fig.suptitle("Seaquest: 100 episodes per condition; pointwise 95% mean-return intervals")
    save(fig, "switching-frequency")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True, constrained_layout=True)
    for ax, pair in zip(axes, pairs):
        for offset, baseline in zip((-.12, 0, .12), (*pair, "solo_mean_descriptive")):
            rows = [r for r in stats["full_game"]["comparisons"] if r["pair"] == list(pair) and r["baseline"] == baseline]
            color = colors.get(baseline, "#333333")
            label = baseline if baseline != "solo_mean_descriptive" else "Solo mean (descriptive)"
            for i, row in enumerate(rows):
                x = np.log10(row["interval"]) + offset
                point(ax, x, row["mean_delta"], row["family_ci_low"], row["family_ci_high"], color, label if i == 0 else None)
        ax.axhline(0, color="black", linewidth=.8)
        ax.set_xticks(range(4), [str(k) for k in ks])
        ax.set_xlabel("Decisions between switches, K")
        ax.set_title(" / ".join(pair))
        ax.grid(axis="y", alpha=.2)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Switching minus reference return")
    fig.suptitle("Full-game effects: Bonferroni intervals for all 36 prespecified contrasts")
    save(fig, "full-game-effects")

    directions = stats["paired"]["directions"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    ax = axes[0]
    labels = []
    for i, row in enumerate(directions):
        r = row["primary"]
        labels.append(f"{row['source']} → {row['receiver']}")
        if r["estimable"]:
            ax.hlines(i, r["ci_low"], r["ci_high"], color=colors[row["source"]])
            ax.plot(r["mean"], i, "o", color=colors[row["source"]])
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.axvline(0, color="black", linewidth=.8)
    ax.grid(axis="x", alpha=.2)
    ax.set_xlabel("Receiver − source continuation return")
    ax.set_title("Six-direction family-adjusted intervals")
    matrix = stats["paired"]["return_matrix"]
    values = np.array([[matrix[s][r].get("mean", np.nan) for r in agents] for s in agents])
    ax = axes[1]
    image = ax.imshow(values, cmap="Blues")
    for i in range(3):
        for j in range(3):
            r = matrix[agents[i]][agents[j]]
            text = f"{r['mean']:.0f}\nn={r['episodes']}" if r["estimable"] else "Missing"
            ax.text(j, i, text, ha="center", va="center", color="white" if image.norm(values[i, j]) > .55 else "black")
    ax.set_xticks(range(3), agents)
    ax.set_yticks(range(3), agents)
    ax.set_xlabel("Continuing policy")
    ax.set_ylabel("Source of saved state")
    ax.set_title("Descriptive continuation-return means")
    fig.colorbar(image, ax=ax, shrink=.75)
    fig.suptitle("Same saved state within each row; τ=1000, H=1000 decisions or game over")
    save(fig, "directional-handoffs")

    fig, ax = plt.subplots(figsize=(11, 6), constrained_layout=True)
    for group, color, offset in (("low", "#b35806", -.2), ("normal", "#2166ac", 0), ("unclassified", "#777777", .2)):
        first = True
        for i, row in enumerate(directions):
            r = row["oxygen_subgroups"][group]
            if not r["estimable"]:
                continue
            if r["episodes"] > 1:
                ax.hlines(i + offset, r["ci_low"], r["ci_high"], color=color)
            ax.plot(r["mean"], i + offset, "o", color=color, markerfacecolor="white" if r["small_group"] else color,
                    label=group if first else None)
            label = f" n={r['episodes']}" + ("; no CI" if r["episodes"] == 1 else "")
            ax.annotate(label, (r["ci_high"], i + offset), xytext=(4, 0), textcoords="offset points", fontsize=8, va="center")
            first = False
    ax.set_yticks(range(6), labels)
    ax.invert_yaxis()
    ax.axvline(0, color="black", linewidth=.8)
    ax.grid(axis="x", alpha=.2)
    ax.set_xlabel("Receiver − source continuation return")
    ax.legend()
    ax.set_title("Secondary oxygen contexts: pointwise 95% intervals\nOpen markers: n<20; observational subgroups, no causal oxygen attribution")
    save(fig, "oxygen-contexts")


def report(bundle, destination, stats, run):
    config = run["configuration"]
    full, paired = stats["full_game"], stats["paired"]
    agents = config["agents"]
    pairs = list(itertools.combinations(agents, 2))
    episodes_path = bundle / "episodes.jsonl"
    episodes = [json.loads(line) for line in episodes_path.read_text().splitlines()] if episodes_path.exists() else []
    bank_path = bundle / "bank.jsonl"
    bank = [json.loads(line) for line in bank_path.read_text().splitlines()] if bank_path.exists() else []
    resolved = {}
    for pair in pairs:
        for k in config["intervals"]:
            individual = [r for r in full["comparisons"] if r["pair"] == list(pair)
                          and r["interval"] == k and r["baseline"] in pair]
            signs = [evidence(r) for r in individual]
            resolved[pair, k] = ("lower than both solos" if signs == ["Decrease"] * 2 else
                                "higher than both solos" if signs == ["Increase"] * 2 else
                                "no resolved improvement or decrease against both solos")
    below_both = sum(s == "lower than both solos" for s in resolved.values())
    above_both = sum(s == "higher than both solos" for s in resolved.values())
    paired_decreases = sum(evidence(r["primary"]) == "Decrease" for r in paired["directions"])
    paired_increases = sum(evidence(r["primary"]) == "Increase" for r in paired["directions"])
    lines = ["# Seaquest switching study", "",
        "This fresh frozen-policy evaluation tests the three published modern-DQN training runs, all three pairs, four periodic switching frequencies, and all six directional paired handoffs. The agents are independently trained; their solo scores differ and skill equivalence is not established.", "",
        f"**Main results:** the 36-contrast full-game family supports switching returns below both constituent solos in {below_both}/12 pair/frequency conditions and above both in {above_both}/12. The separate six-direction paired family supports {paired_decreases} negative and {paired_increases} positive continuation effects. Unresolved intervals are not equivalence findings.", "",
        "At the fastest tested frequency, K=1:", ""]
    for pair in pairs:
        lines.append(f"- {'–'.join(pair)}: {resolved[pair, 1]}.")
    all_interval_losses = ["–".join(pair) for pair in pairs
                           if all(resolved[pair, k] == "lower than both solos" for k in config["intervals"])]
    if all_interval_losses:
        lines += ["", "For " + ", ".join(all_interval_losses) + ", the adjusted intervals support lower returns than both solos at **every tested K**. The losses are therefore relative to either solo choice, including the lower-scoring constituent. This establishes a cost of those particular policy combinations under the tested protocol; it does not isolate a penalty between equally skilled agents."]
    lines += ["",
        "## Full-game results", "",
        "| Solo agent | Episodes | Mean episode return [pointwise 95% interval] |", "|---|---:|---:|"]
    for a in agents:
        r = full["summaries"]["solo-" + a]
        lines.append(f"| {a} | {r['episodes']} | {interval(r)} |")
    lines += ["", "| Pair | K | Mean switching return [pointwise 95% interval] | Episodes with actual handoffs |", "|---|---:|---:|---:|"]
    for pair in pairs:
        for k in config["intervals"]:
            name = f"periodic-{pair[0]}-{pair[1]}-K{k}"
            lines.append(f"| {'–'.join(pair)} | {k} | {interval(full['summaries'][name])} | {full['handoff_coverage'][name]['exposed']}/100 |")
    lines += ["", "[Frequency curves](../data/seaquest-switching-final/switching-frequency.png) · [Adjusted effect intervals](../data/seaquest-switching-final/full-game-effects.png)", "",
        "Every switching condition contains 100 episodes, with exactly 50 starting with each member. All 1,500 episodes are retained, including episodes ending before a scheduled handoff. K counts agent decisions, each up to four emulator frames. Solos are reused across comparisons, not counted repeatedly as independent episodes.", "",
        "| Pair | K | Reference | Switching − reference [family-adjusted interval] | Supported sign |", "|---|---:|---|---:|---|"]
    for r in full["comparisons"]:
        name = r["baseline"] if r["baseline"] != "solo_mean_descriptive" else "Solo mean (descriptive)"
        lines.append(f"| {'–'.join(r['pair'])} | {r['interval']} | {name} | {interval(r, True)} | {evidence(r)} |")
    lows = [r for r in full["comparisons"] if r["baseline"] != "solo_mean_descriptive" and evidence(r) == "Decrease"]
    highs = [r for r in full["comparisons"] if r["baseline"] != "solo_mean_descriptive" and evidence(r) == "Increase"]
    lines += ["", f"Across the 24 comparisons against individual solo policies, the prespecified family-adjusted intervals support {len(lows)} decreases and {len(highs)} increases; the remaining signs are unresolved. These are dependent contrasts, not independent replications.", "",
        "All 36 full-game contrasts use two-sided Bonferroni intervals (alpha=.05/36 each), with 100,000 common environment-seed-block bootstrap draws. Pointwise return intervals in the first tables are descriptive. A confidence interval containing zero does not establish equivalence or absence of a meaningful effect. The constituent solo mean is a descriptive reference, not an exact causal counterfactual. The design does not include a primary direct K-versus-K contrast; numerical ordering of frequencies alone does not establish that one frequency is better.", "",
        "## Paired directional handoffs", "",
        "| Source | Attempted | Eligible at τ=1000 | Eligibility rate |", "|---|---:|---:|---:|"]
    for a, r in paired["eligibility"].items():
        lines.append(f"| {a} | {r['attempted']} | {r['eligible']} | {100*r['rate']:.1f}% |")
    lines += ["", "| Handoff | Source episodes | Receiver − source return [family-adjusted interval] | Supported sign |", "|---|---:|---:|---|"]
    for row in paired["directions"]:
        r = row["primary"]
        lines.append(f"| {row['source']} → {row['receiver']} | {r.get('episodes', 0)} | {interval(r, True)} | {evidence(r)} |")
    lines += ["", "Positive differences favor handing control to the receiver; negative differences favor letting the source continue. Each branch starts from the identical emulator state, sticky-action reconstruction, observation history, clock and external randomness. Branches run for H=1000 decisions or until game over. Eligible episodes supply three branches, with the source branch reused across its two directional comparisons.", "",
        "The six primary directions use source-episode bootstrap resampling and two-sided Bonferroni intervals (alpha=.05/6 each). Receiver branches stay with their source episode; shared source draws preserve dependence. These intervals form a separately declared family from the full-game question. No pooled cross-family 5% error-rate claim is made. Results are conditional on surviving to τ and do not estimate arbitrary-time handoff effects.", "",
        "Source × receiver continuation values, mean [pointwise 95% interval]:", "",
        "| Source of state | seed0 continues | seed1 continues | seed2 continues |", "|---|---:|---:|---:|"]
    for s in agents:
        lines.append("| " + s + " | " + " | ".join(interval(paired["return_matrix"][s][r]) for r in agents) + " |")
    lines += ["", "[Directional handoff figure](../data/seaquest-switching-final/directional-handoffs.png)", "",
        "Within each row policies face the same saved states. Different rows contain different source-generated distributions. Opposite directions are therefore not a controlled reversal on one common state distribution. A directional effect can reflect unequal policy ability, context-specific control or incompatibility. It does not by itself identify which mechanism applies or show training-state memorization.", "",
        "## Secondary oxygen-context breakdown", "",
        "| Handoff | Context | Source episodes | Receiver − source [pointwise 95% interval] | Caution |", "|---|---|---:|---:|---|"]
    for row in paired["directions"]:
        for group, r in row["oxygen_subgroups"].items():
            lines.append(f"| {row['source']} → {row['receiver']} | {group} | {r.get('episodes', 0)} | {interval(r, True)} | {'Fewer than 20 states' if r['small_group'] else ''} |")
    lines += ["", "| Handoff | Low states | Normal states | Low − normal difference [pointwise 95% interval] | Caution |", "|---|---:|---:|---:|---|"]
    for row in paired["directions"]:
        r = row["low_minus_normal"]
        low, normal = r.get("low_episodes", 0), r.get("normal_episodes", 0)
        value = interval(r, True)
        if r["estimable"] and min(low, normal) < 2:
            value = f"{r['mean']:+.2f} (descriptive only; one state in a context)"
        lines.append(f"| {row['source']} → {row['receiver']} | {low} | {normal} | {value} | {'Fewer than 20 states in a context' if min(low, normal)<20 else ''} |")
    lines += ["", "[Oxygen-context figure](../data/seaquest-switching-final/oxygen-contexts.png)", "",
        "Low means RAM oxygen 1–16, normal means 17–64, with underwater position and no crash flag. All other states remain unclassified. The corrected pixel check is required at the saved state. The previously validated decoder recognizes both white and dark warning-phase remaining oxygen. These are secondary observational subgroup intervals without multiplicity adjustment, with a small-group warning below 20 episodes. Differences in progress, geometry and difficulty can confound oxygen-context comparisons; a loss or death is not attributable to oxygen from this analysis alone.", "",
        "A context represented by only one source episode has no useful bootstrap estimate of its population uncertainty. Its raw bootstrap interval, retained in the numerical file for transparency, is not displayed as inferential evidence here. Small-context low-minus-normal differences cannot establish an oxygen-specific mechanism.", "",
    ]
    if bank:
        eligible = [r for r in bank if r["eligible"]]
        matched = sum(r["oxygen_pixels"]["matches"] for r in eligible)
        lines += [f"Saved-state oxygen pixel checks matched in {matched}/{len(eligible)} eligible states. Failed checks are retained in the primary analysis with unclassified oxygen context.", ""]
    if episodes:
        checks = sum(r["diagnostics"]["oxygen_pixel_checks"] for r in episodes)
        matches = sum(r["diagnostics"]["oxygen_pixel_matches"] for r in episodes)
        lines += ["## Descriptive episode diagnostics", "",
            f"The corrected oxygen check matched {matches:,}/{checks:,} sampled full-game frames. Pixel measurements are read-only and change no actions or rewards.", "",
            "| Condition | Mean decisions | Episodes reaching frame cap | Handoffs | Life-loss windows | Termination windows |", "|---|---:|---:|---:|---:|---:|"]
        for name in sorted(full["summaries"]):
            selected = [r for r in episodes if r["condition"] == name]
            n = len(selected)
            lines.append(f"| {name} | {sum(r['decisions'] for r in selected)/n:.1f} | {sum(r['frames']>=config['max_frames'] for r in selected)}/{n} | {sum(r['handoffs'] for r in selected):,} | {sum(r['life_loss_windows'] for r in selected):,} | {sum(r['termination_windows'] for r in selected):,} |")
        lines += ["", "Post-handoff windows extend up to ten decisions and can end early. Event counts have very different exposure across K, and frequent-switching windows overlap. They are neither independent trials nor estimates of excess life loss attributable to switching. A frame-cap termination can coincide with game over and is not assigned a unique cause.", ""]
    lines += [
        "## Controls, provenance and limitations", "",
        "Before different-policy collection, all six mid-game identical-copy comparisons, all six durable snapshot replays, and all 24 periodic copy comparisons passed exact trajectory checks. The mid-game controls compare an untouched continuation with restored play; restoring uses seeded requested-action reconstruction to recover hidden sticky-action history omitted by ALE 0.7.4 native cloning. All four K values and both starting orders were exercised for every agent.", "",
        "The frozen implementation preserves the original ALEModern dynamics: four stacked 84×84 grayscale observations, action repetition four, sticky probability .25, epsilon .001, unclipped evaluation rewards, and a 108,000-emulator-frame limit. Evaluation uses model.eval() and gradient-free inference. No serving assistance, FIRE reset, life-loss reset, new training or checkpoint reselection was used. Dependency, ROM, checkpoint and action-mapping identities are in `run.json`; checkpoints and ROM remain local.", "",
        "Full-game seeds 160000–160099 and paired source seeds 165000–165099, 166000–166099 and 167000–167099 are fresh and disjoint from calibration/controls. Exploration and schedule seeds are respectively environment seed +1,000,000 and +2,000,000. Counts, endpoints, thresholds and analysis were frozen locally before outcomes, not externally registered. The fixed cohort was not enlarged after inspecting effects.", "",
        "Ten-decision post-handoff events are descriptive; K=1 windows overlap and must not be treated as independent samples. The frequency result is specific to deterministic periodic schedules; other timing rules require separate evaluation. Only three training runs are available; policy pairs share agents and seeds. The study establishes neither score equivalence nor a general property of RL policies. It does not measure whether states appeared during training. Full-game performance and conditional continuation performance answer different questions and should not be merged into a single effect.", ""]
    verification_path = bundle / "verification.json"
    if verification_path.exists():
        v = json.loads(verification_path.read_text())
        lines += [f"Final verification: {v['linux_tests']} Linux tests passed; typechecking passed for {v['typechecked_modules']} evaluation modules; raw trace audit passed; compact numerical results reproduced byte for byte; all frozen study inputs remain unchanged.", ""]
    audit_path = bundle / "trace-audit.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text())
        lines += [f"The independent audit reconciled {audit['full_episodes']:,} complete full games ({audit['full_decisions']:,} decisions), {audit['paired_attempts']} source attempts ({audit['prefix_decisions']:,} prefix decisions), and {audit['continuation_branches']} matched continuations ({audit['continuation_decisions']:,} continuation decisions). The collection records {run['elapsed_seconds']/60:.1f} minutes of monotonic elapsed runtime with two isolated CPU workers, from {run['started_utc']} to {run['completed_utc']}. Analysis, audits and video export add separate time; host suspension can make calendar elapsed time differ.", ""]
    examples_path = bundle / "examples.json"
    if examples_path.exists():
        examples = json.loads(examples_path.read_text())
        lines += ["## Illustrative replays", "",
            "For each direction and each nonzero sign, select the effect nearest that sign cohort's median, breaking ties by source episode ID. This presentation rule was written during collection before inspecting different-policy outcomes. It conditions on the observed sign and does not show its prevalence or establish a mechanism. Missing signs supply no clip. Both panels' saved requested actions reproduce the recorded observations, rewards, lives, clocks and termination exactly. Terminated panels hold their final frame and are labeled.", "",
            "| Direction | Example sign | Episode | Observed delta | Verified side-by-side clip (local) |", "|---|---|---|---:|---|"]
        for case in examples["cases"]:
            lines.append(f"| {case['source']} → {case['receiver']} | {case['sign']} | {case['environment_seed']} | {case['delta']:+.0f} | [MP4](../{case['video']}) |")
        lines += ["", "The [example index](../data/seaquest-switching-final/examples.json) records selection cohorts, hashes and replay counts. Videos remain local outside Git.", ""]
    lines += ["## Reproduction", "",
        "[Protocol](seaquest-switching-protocol.md) · [Frozen plan](../configs/seaquest-switching-final-plan.json) · [Statistics](../data/seaquest-switching-final/statistics.json) · [Episode results](../data/seaquest-switching-final/episodes.jsonl) · [Paired results](../data/seaquest-switching-final/paired.jsonl) · [Source-state bank](../data/seaquest-switching-final/bank.jsonl) · [Independent trace audit](../data/seaquest-switching-final/trace-audit.json)", "",
        "```sh", "python -m switching.seaquest_study_analysis \\", "  --source data/seaquest-switching-final \\", "  --output results/seaquest-switching-reproduced", "python scripts/report-seaquest-study.py", "```", "",
        "Portable analysis verifies hashes and recomputes statistics without replaying the emulator. Full collection requires the local licensed Seaquest ROM, three selected checkpoints and original-dependency Linux image: `python -m switching.seaquest_study execute --plan configs/seaquest-switching-final-plan.json --output results/seaquest-switching-final`. The output directory must be new. Large raw traces and snapshots remain local outside Git. Cite the pretrained repository with the supplied [`gogianu2022agents` entry](citation.bib).", ""]
    destination.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("data/seaquest-switching-final"))
    parser.add_argument("--report", type=Path, default=Path("docs/seaquest-switching-report.md"))
    args = parser.parse_args()
    stats = json.loads((args.bundle / "statistics.json").read_text())
    run = json.loads((args.bundle / "run.json").read_text())
    if run["status"] != "complete":
        raise ValueError("Only completed frozen studies can be reported")
    figures(args.bundle, stats, run["configuration"])
    report(args.bundle, args.report, stats, run)


if __name__ == "__main__":
    main()
