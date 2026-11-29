"""Presentation figure; leaves the locally frozen evaluation implementation unchanged."""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads((args.bundle / "return-summary.json").read_text())
    report = json.loads((args.bundle / "frequency-report.json").read_text())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    selected = sorted([r for r in rows if r["schedule_kind"] == "periodic"], key=lambda r: r["interval"])
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 7), sharex=True, constrained_layout=True)
    x = [r["interval"] for r in selected]
    axes[0].errorbar(x, [r["mean"] for r in selected],
        yerr=[[r["mean"]-r["ci_low"] for r in selected], [r["ci_high"]-r["mean"] for r in selected]],
        fmt="o-", color="#246b9e", capsize=4, label="Switching, pointwise 95% CI")
    solos = {r["controllers"][0]: r["mean"] for r in rows if r["schedule_kind"] == "solo"}
    for agent, color, style in (("seed0", "#278647", "--"), ("seed2", "#cc651c", "-.")):
        axes[0].axhline(solos[agent], color=color, linestyle=style, label=f"{agent} solo: {solos[agent]:.2f}")
    axes[0].set_ylabel("Full-game unclipped return")
    axes[0].set_title("Breakout with identical automatic serve handling")
    axes[0].legend(fontsize=8)
    contrasts = sorted([r for r in report["comparisons"] if r["baseline"] == "solo_mean_descriptive"], key=lambda r: r["interval"])
    axes[1].errorbar(x, [r["mean_delta"] for r in contrasts],
        yerr=[[r["mean_delta"]-r["family_ci_low"] for r in contrasts],
              [r["family_ci_high"]-r["mean_delta"] for r in contrasts]],
        fmt="o-", color="#246b9e", capsize=4)
    axes[1].axhline(0, color="black", linewidth=1)
    axes[1].set_ylabel("Switching − descriptive solo mean\n12-contrast adjusted intervals")
    axes[1].set_xlabel("Switch interval K (all decisions, including forced FIRE)")
    axes[1].set_xscale("log")
    axes[1].set_xticks(x, [str(k) for k in x])
    for ax in axes:
        ax.grid(alpha=.2)
    for suffix in ("png", "pdf"):
        fig.savefig(args.bundle / ("serve-controlled-frequency." + suffix), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
