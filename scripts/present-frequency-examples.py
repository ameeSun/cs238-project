"""Make portable clips and check the clipped RAM paddle location against pixels."""

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--telemetry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    paths = sorted(args.frames.glob("*.npz"))
    fig, axes = plt.subplots(len(paths), 4, figsize=(8, 11), constrained_layout=True)
    checks = matches = 0
    for row, path in enumerate(paths):
        clip = np.load(path)
        frames, decisions = clip["frames"], clip["decisions"]
        episode_slug = path.stem.rsplit("_", 1)[0]
        if episode_slug.endswith("_life"):
            episode_slug = episode_slug[:-5]
        telemetry = np.load(args.telemetry / (episode_slug + ".npz"))["rows"]
        for screen, d in zip(frames, decisions):
            center = int(telemetry[d, 3])
            left, right = max(8, center-8), min(152, center+8)
            checks += 1
            matches += int(bool((screen[190, left:right] == [200, 72, 72]).all()))
        imageio.mimsave(args.output / (path.stem + ".gif"), frames, duration=200, loop=0)
        for col, i in enumerate(np.linspace(0, len(frames)-1, 4).astype(int)):
            axes[row, col].imshow(frames[i])
            axes[row, col].set_title("decision " + str(decisions[i]), fontsize=8)
            if col == 0:
                outcome = "life loss" if path.stem.endswith("life_loss") else "rebound"
                axes[row, col].set_title(episode_slug.split("_")[0] + ": " + outcome + "\ndecision " + str(decisions[i]), fontsize=8)
            axes[row, col].axis("off")
        axes[row, 0].set_ylabel(path.stem, fontsize=7)
    fig.suptitle("Recorded action replays: successful rebounds and life losses\nSlow motion; examples illustrate outcomes, not causal policy corrections", fontsize=11)
    fig.savefig(args.output / "example-frames.png", dpi=160)
    plt.close(fig)
    report = dict(checked_frames=checks, paddle_expected_pixels_present=matches,
                  selection="All exported frames from four declared illustrative clips; not a random validation sample",
                  rule="RAM72-47 is nominal paddle left; 16-pixel interval clipped to [8,152). Expected paddle pixels at y190 must be red. Extra pixels may be ball/walls.")
    (args.output / "pixel-validation.json").write_text(json.dumps(report, indent=2) + "\n")
    if matches != checks:
        raise ValueError("Paddle pixels disagree with clipped RAM geometry")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
