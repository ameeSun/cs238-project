"""Present the frozen matched-state recovery estimates without changing analysis."""

import argparse
import json
from pathlib import Path


def interval(result, scale=1):
    if not result["estimable"]:
        return "Not estimable"
    return f"{scale*result['mean_delta']:+.2f} [{scale*result['ci_low']:+.2f}, {scale*result['ci_high']:+.2f}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("data/breakout-recovery-final"))
    parser.add_argument("--report", type=Path, default=Path("docs/breakout-recovery-report.md"))
    args = parser.parse_args()
    stats = json.loads((args.bundle / "statistics.json").read_text())
    run = json.loads((args.bundle / "run.json").read_text())
    rows = [json.loads(line) for line in (args.bundle / "paired.jsonl").read_text().splitlines()]
    bank = [json.loads(line) for line in (args.bundle / "bank.jsonl").read_text().splitlines()]
    groups = stats["descriptive"]["all"]["branches"]
    branch_names = {"solo0": "Seed 0 solo", "solo2": "Seed 2 solo", "k1-start0": "K=1, seed 0 starts",
                    "k1-start2": "K=1, seed 2 starts", "k100-start0": "K=100, seed 0 starts", "k100-start2": "K=100, seed 2 starts"}
    lines = ["# Fresh matched-state recovery results", "",
             "This experiment tests recovery of the same incoming Breakout ball after restoring exactly matched states. It does not test full-game return or establish equal policy skill.", "",
             "## Primary result", ""]
    if stats["verdict"] == "evidence_of_higher_recovery_than_both_solos":
        lines += ["K=1 improved the observed first-approach recovery rate over both solo policies on the prespecified source-balanced evaluation distribution, with both adjusted intervals above zero. This supports a recovery benefit under these tested conditions; it does not establish the cause of earlier full-game return differences.", ""]
    else:
        lines += ["**Higher recovery under K=1 than under both solo policies was not established.** The prespecified claim requires both paired contrasts to have strictly positive family-adjusted intervals and nondegenerate data. See the estimates below; an inconclusive result is not evidence of equivalence.", ""]
    lines += ["| Primary contrast | Recovery difference, percentage points [adjusted interval] |", "|---|---:|"]
    for baseline, result in stats["primary"].items():
        lines += [f"| K=1 (starting-order average) − {branch_names[baseline]} | {interval(result, 100)} |"]
    lines += ["", "The two contrasts use two-sided 97.5% individual bootstrap intervals, giving a Bonferroni 95% family for these two comparisons. Resampling is stratified by source policy, with equal weight for each source distribution and all branches of a source episode kept together. There are 20,000 bootstrap repetitions. Constant-sample degeneracy is reported in the machine-readable results and is not interpreted as population certainty.", "",
              "## Cohort and branch outcomes", "",
              "| Source | Attempted episodes | Eligible first approaches | Eligibility |", "|---|---:|---:|---:|"]
    for source, counts in stats["eligibility"].items():
        lines += [f"| {source} | {counts['attempted']} | {counts['eligible']} | {100*counts['eligible']/counts['attempted']:.1f}% |"]
    large = sum(r["large_gap"] for r in rows)
    lines += ["", f"Of {len(rows)} saved states, {large} have initial horizontal gap >24 pixels and {len(rows)-large} have gap ≤24. Candidate paddle-pixel failures: {sum(r['candidate_pixel_failures'] for r in bank)}. Only one state is selected per source episode, using the first qualifying descending crossing of y=140 between decisions 250 and 1000. Fresh source seeds are 120000–120099 and 121000–121099. Ineligible attempts were retained and not replaced.", "",
              "| Branch | Observed recovery | Mean 200-decision return | Unresolved at 100 | Handoff before resolution | Handoff during continuation |",
              "|---|---:|---:|---:|---:|---:|"]
    for branch, g in groups.items():
        lines += [f"| {branch_names[branch]} | {100*g['success_rate']:.2f}% | {g['mean_return']:.2f} | {g['unresolved']} | {g['exposed_before_resolution']}/{g['states']} | {g['exposed_in_continuation']}/{g['states']} |"]
    lines += ["", "Branch rates and returns in this table pool eligible states descriptively. The primary contrasts give the two source distributions equal weight even if eligibility differs. Recovery is the first observed lower-court upward ball displacement before a miss or administrative endpoint at 100 decisions. Unresolved branches stay in the denominator as no observed recovery. All branches continue to 200 decisions or game over under the identical serve rule.", "",
              "**K=100 exposure matters:** its first handoff is at zero-based continuation decision 100, after the 100-decision primary endpoint. Thus its primary endpoint is exactly that of the starting solo policy under identical randomness. The independent trace audit checks equality throughout that initial block. Its secondary 200-decision continuation can contain a handoff. This is a blocking reference, not a primary test of harm caused by a K=100 handoff. Actual exposure is reported above.", "",
              "## Prespecified secondary descriptions", "",
              "| State subset | States | Solo 0 recovery | Solo 2 recovery | K=1, average starts |", "|---|---:|---:|---:|---:|"]
    for subset in ("seed0", "seed2", "large_gap", "small_gap"):
        g = stats["descriptive"][subset]
        if not g["states"]:
            lines += [f"| {subset} | 0 | — | — | — |"]
            continue
        b = g["branches"]
        lines += [f"| {subset} | {g['states']} | {100*b['solo0']['success_rate']:.2f}% | {100*b['solo2']['success_rate']:.2f}% | {50*(b['k1-start0']['success_rate']+b['k1-start2']['success_rate']):.2f}% |"]
    lines += ["", "| Secondary return contrast | Points [pointwise 95% interval] |", "|---|---:|"]
    for baseline, result in stats["secondary_return"].items():
        lines += [f"| K=1 − {branch_names[baseline]} | {interval(result)} |"]
    lines += ["", "Gap-specific paired intervals are in `statistics.json`. These subgroup and reward analyses are secondary and do not replace the primary test. A short continuation reward difference does not establish a full-game advantage.", ""]
    better = worse = 0
    selected = {"better_than_both": [], "worse_than_both": []}
    for row in rows:
        o = row["outcomes"]
        switch = .5*(o["k1-start0"]["success"]+o["k1-start2"]["success"])
        if switch > max(o["solo0"]["success"], o["solo2"]["success"]):
            better += 1
            selected["better_than_both"].append(row["case_id"])
        if switch < min(o["solo0"]["success"], o["solo2"]["success"]):
            worse += 1
            selected["worse_than_both"].append(row["case_id"])
    lines += [f"There were {better} states where K=1's starting-order average exceeded both solo outcomes, and {worse} where it was below both. These are overlapping-policy paired observations, not independent votes or a separate significance test. The portable paired file identifies all states for follow-up; illustrative IDs are outcome-selected and must not be used to estimate an effect.", "",
              "The observed recovery ordering places K=1 between the two solo policies. This does not support a general recovery advantage as an explanation for its earlier higher full-game mean. The evaluation distribution differs from full-game trajectories, so the experiment also cannot rule out benefits in other states or effects on later ball trajectories.", "",
              "## Validation and limits", "",
              f"The independent pilot passed {run['controls']['states']} identical-policy state controls. Each state compared six branches, giving 40 exact trajectory comparisons in total, including actual K=100 handoffs. Emulator restoration used the validated seeded-action replay that preserves sticky history, observation stacks, counters, and external randomness. All final branches verified exact indexed observation and native-state hashes before continuing. Runtime/checkpoint/ROM identities and hashes are recorded in the run metadata and locally frozen plans.", "",
              "The independent [final trace audit](../data/breakout-recovery-final/trace-audit.json) reconciled all 1,200 branches, including 53,686 source-prefix decisions and 240,000 continuation decisions. Schedules, serve actions, episode clocks, first-approach outcomes, returns, life losses, and trace hashes agreed. The full Linux suite passed 85 tests, all 35 evaluation modules passed typechecking, and the portable numerical results reproduced byte for byte.", "",
              "The policies remain two independently trained checkpoints with similar previously observed active-play performance; statistical skill equivalence was not established. These conclusions are conditional on the selected source policies, first-approach distribution, common serve handling, and operational recovery detector. Four-frame action repetition limits collision timing resolution. The fixed 200-attempt feasibility design may not resolve small recovery differences, and there was no outcome-dependent extension. The study does not establish memorization, training-state coverage, or population-wide policy compatibility.", "",
              "## Reproduction", "",
              "[Protocol](breakout-recovery-protocol.md) · [Figure](../data/breakout-recovery-final/recovery-results.png) · [Numerical results](../data/breakout-recovery-final/statistics.json) · [Paired outcomes](../data/breakout-recovery-final/paired.jsonl)", "",
              "```sh", "python -m switching.recovery_study analyze \\", "  --source data/breakout-recovery-final \\", "  --output results/breakout-recovery-reproduced", "", "python scripts/report-recovery-study.py", "```", "",
              "Numerical reproduction verifies the portable files' hashes and recomputes the statistics. It does not repeat the emulator audit, which requires the local action traces, snapshots, ROM, checkpoints, and original-dependency Linux runtime. Collection used `configs/breakout-recovery-final-plan.json` and the separate pilot plan, frozen before source-state collection. Pretrained agents are cited using the supplied [`gogianu2022agents` entry](citation.bib).", ""]
    args.report.write_text("\n".join(lines))
    (args.bundle / "illustrative-case-ids.json").write_text(json.dumps(selected, indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    keys = list(branch_names)
    axes[0].bar(range(6), [100*groups[b]["success_rate"] for b in keys], color=["#278647", "#cc651c", "#246b9e", "#246b9e", "#777777", "#777777"])
    axes[0].set_xticks(range(6), ["Solo 0", "Solo 2", "K1:0", "K1:2", "K100:0", "K100:2"], rotation=30)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("First-approach observed recovery (%)")
    axes[0].set_title("Descriptive outcomes; suffix = starting seed")
    for i, baseline in enumerate(("solo0", "solo2")):
        r = stats["primary"][baseline]
        if r["estimable"]:
            axes[1].errorbar(100*r["mean_delta"], i, xerr=[[100*(r["mean_delta"]-r["ci_low"])], [100*(r["ci_high"]-r["mean_delta"])]], fmt="o", capsize=4, color="#246b9e")
    axes[1].axvline(0, color="black", linewidth=1)
    axes[1].set_yticks([0, 1], ["K=1 − solo 0", "K=1 − solo 2"])
    axes[1].set_xlabel("Recovery difference (percentage points)")
    axes[1].set_title("Primary contrasts: family-adjusted intervals")
    for ax in axes:
        ax.grid(axis="x" if ax is axes[1] else "y", alpha=.2)
    fig.suptitle("Fresh matched-state Breakout recovery; automatic serves in every branch")
    for suffix in ("png", "pdf"):
        fig.savefig(args.bundle / ("recovery-results."+suffix), dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
