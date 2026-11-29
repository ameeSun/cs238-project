"""Export the completed active-play equivalence result as a scientific figure."""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads((args.bundle / "equivalence-report.json").read_text())
    if not result["audit_passed"]:
        raise ValueError("Plot requires completed audited inference")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [dict(result, label=f'Balanced mixture (n={result["states"]}), 95% CI')]
    rows += [dict(r, label=f'{r["source"]} source (n={r["states"]}), 97.5% CI') for r in result["source_results"]]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.axvspan(-10, 10, color="#e3eddf", label="Primary ±10 tolerance")
    ax.axvline(-5, linestyle=":", color="#77966b", linewidth=1)
    ax.axvline(5, linestyle=":", color="#77966b", linewidth=1)
    ax.axvline(0, color="black", alpha=.3, linewidth=1)
    for y, row in enumerate(rows):
        ax.errorbar(row["mean_delta"], y,
            xerr=[[row["mean_delta"] - row["ci_low"]], [row["ci_high"] - row["mean_delta"]]],
            fmt="o", capsize=4, color="#234b70" if y == 0 else "#666666")
    ax.set_yticks(range(len(rows)), [r["label"] for r in rows])
    ax.invert_yaxis()
    ax.set_ylim(2.6, -.6)
    ax.set_xlabel("Paired continuation return: seed 0 − seed 2 (points)")
    ax.set_title("Fresh active-play states with common automatic serve handling")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, -.65), frameon=False)
    ax.grid(axis="x", alpha=.15)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(args.bundle / ("equivalence-intervals." + suffix), dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
