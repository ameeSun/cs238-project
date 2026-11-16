"""Standalone scientific figures from episode-clustered summary tables."""

from collections import defaultdict
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence

from .provenance import Panel


def plot(rows: Sequence[Dict[str, Any]], destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(destination / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    panels: Dict[Panel, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        panels[Panel.from_record(row)].append(row)
    for identity, panel in panels.items():
        game, epsilon = identity.game, identity.epsilon
        prefix = identity.filename()
        solos = {row["controllers"][0]: row["mean"] for row in panel
                 if row["schedule_kind"] == "solo" and row["mean"] is not None}
        pairs = sorted({tuple(row["controllers"]) for row in panel
                        if row["schedule_kind"] in {"periodic", "random"}})
        for pair in pairs:
            fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
            for kind in ("periodic", "random"):
                selected = sorted((row for row in panel if row["schedule_kind"] == kind
                                   and tuple(row["controllers"]) == pair and row["mean"] is not None),
                                  key=lambda row: row["interval"])
                if not selected:
                    continue
                x = [row["interval"] for row in selected]
                y = [row["mean"] for row in selected]
                lower = [row["mean"] - row["ci_low"] if row["ci_low"] is not None else 0 for row in selected]
                upper = [row["ci_high"] - row["mean"] if row["ci_high"] is not None else 0 for row in selected]
                ax.errorbar(x, y, yerr=[lower, upper], marker="o", capsize=3, label=kind)
            references = [solos[name] for name in pair if name in solos]
            for name in pair:
                if name in solos:
                    ax.axhline(solos[name], linestyle=":", label=f"{name} solo")
            if len(references) == 2:
                ax.axhline(sum(references) / 2, color="black", linestyle="--", label="solo mean (descriptive)")
            ax.set(xscale="log", xlabel="Mean switching interval (agent decisions)",
                   ylabel="Unclipped full episode return", title=f"{game}: {' / '.join(pair)}, epsilon={epsilon}")
            ax.legend(fontsize="small")
            name = destination / f"{prefix}-{'-'.join(pair)}-frequency"
            fig.savefig(str(name) + ".png", dpi=180)
            fig.savefig(str(name) + ".pdf")
            plt.close(fig)
        directions = [row for row in panel if row["metric"] == "delta" and row["mean"] is not None]
        for tau, horizon in sorted({(row["tau"], row["horizon"]) for row in directions}):
            selected = [row for row in directions if (row["tau"], row["horizon"]) == (tau, horizon)]
            names = sorted({row[key] for row in selected for key in ("source", "target")})
            matrix = np.full((len(names), len(names)), np.nan)
            for row in selected:
                matrix[names.index(row["source"]), names.index(row["target"])] = row["mean"]
            extent = max(abs(float(value)) for value in matrix.flat if np.isfinite(value)) or 1
            fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
            heatmap = ax.imshow(matrix, cmap="RdBu", vmin=-extent, vmax=extent)
            ax.set(xticks=range(len(names)), yticks=range(len(names)), xticklabels=names, yticklabels=names,
                   xlabel="Receiving agent", ylabel="Source agent",
                   title=f"{game}: continuation delta, tau={tau}, H={horizon}")
            if selected[0].get("interval_label"):
                ax.set_title(f"{game}: continuation delta, tau={tau}, H={horizon}\n"
                             + selected[0]["interval_label"], fontsize=10)
            for row in selected:
                label = f"{row['mean']:.2g}"
                if row["ci_low"] is not None:
                    label += f"\n[{row['ci_low']:.2g}, {row['ci_high']:.2g}]"
                ax.text(names.index(row["target"]), names.index(row["source"]), label,
                        ha="center", va="center", fontsize="small",
                        color="white" if abs(row["mean"]) > 0.55 * extent else "black")
            fig.colorbar(heatmap, ax=ax, label="Receiving minus source continuation return")
            name = destination / f"{prefix}-tau{tau}-H{horizon}-directional"
            fig.savefig(str(name) + ".png", dpi=180)
            fig.savefig(str(name) + ".pdf")
            plt.close(fig)
