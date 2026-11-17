"""Export category illustrations by source-state filters, never by outcomes."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

from .launch_study import ball_state, native_bytes, restore_recipe
from .policies import ALEEnvironment, load_upstream
from .study import file_hash


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, default=Path("third_party/atari-agents"))
    args = parser.parse_args()
    manifest = json.loads((args.evaluation / "run.json").read_text())
    if (manifest["status"] != "complete" or manifest["bank_sha256"] != file_hash(args.bank / "bank.jsonl")
            or manifest["records_sha256"] != file_hash(args.evaluation / "records.jsonl")):
        raise ValueError("Images require the completed hash-verified study")
    bank = [json.loads(line) for line in (args.bank / "bank.jsonl").read_text().splitlines()]
    selectors = [("waiting-before-launch", "seed0", "waiting_launch"),
                 ("active-no-recent-reward", "seed2", "active_no_recent_reward"),
                 ("active-recent-reward", "seed2", "active_recent_reward")]
    selected: List[Dict[str, Any]] = []
    for label, source, category in selectors:
        candidates = [r for r in bank if r["eligible"] and r["source"] == source and r["context"] == category]
        if candidates:
            selected.append(dict(min(candidates, key=lambda r: r["case_id"]), label=label, normalized=False))
    waiting = next((r for r in selected if r["context"] == "waiting_launch"), None)
    if waiting:
        selected.insert(1, dict(waiting, label="waiting-after-common-launch", normalized=True))
    args.output.mkdir(parents=True, exist_ok=False)
    import torch
    from PIL import Image
    torch.set_num_threads(1)
    original = load_upstream(args.upstream)
    arrays, evidence = [], []
    for row in selected:
        if row["normalized"]:
            path = args.evaluation / "normalized-snapshots" / (row["case_id"] + ".pt")
            expected_native = None
            with (args.evaluation / "records.jsonl").open() as stream:
                for line in stream:
                    if all(token in line for token in ('"case_id": "' + row["case_id"] + '"',
                            '"stage": "standardized_launch"', '"branch": "continue"', '"type": "branch_start"')):
                        expected_native = json.loads(line)["native_state_sha256"]
                        break
            if expected_native is None:
                raise ValueError("Missing common-launch branch identity")
        else:
            path = args.bank / row["snapshot_file"]
            if file_hash(path) != row["snapshot_sha256"]:
                raise ValueError("Original state file changed")
            expected_native = row["native_state_sha256"]
        payload = torch.load(path, map_location="cpu")
        env = ALEEnvironment(original, "Breakout", row["seeds"]["environment"])
        try:
            if env.metadata() != manifest["environment"]:
                raise ValueError("Image environment differs from study")
            restore_recipe(env, payload)
            if hashlib.sha256(native_bytes(env)).hexdigest() != expected_native:
                raise ValueError("Illustration differs from the evaluated source state")
            rgb = env.rgb()
            Image.fromarray(rgb).save(args.output / (row["label"] + ".png"))
            arrays.append((row["label"], row["case_id"], rgb))
            evidence.append(dict(label=row["label"], case_id=row["case_id"], source=row["source"],
                source_category=row["context"], normalized=row["normalized"], decision=env.decisions,
                ball=ball_state(env, True), native_state_sha256=expected_native,
                selection="lowest case ID for the stated source/category, followed by the same state's common launch; no returns used"))
        finally:
            env.close()
    import os
    os.environ.setdefault("MPLCONFIGDIR", str(args.output / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(arrays), figsize=(3 * len(arrays), 4), constrained_layout=True, squeeze=False)
    for ax, (label, identity, rgb) in zip(axes[0], arrays):
        ax.imshow(rgb, interpolation="nearest")
        ax.set_title(label.replace("-", " ") + "\n" + identity, fontsize=9)
        ax.axis("off")
    for suffix in ("png", "pdf"):
        fig.savefig(args.output / ("state-category-examples." + suffix), dpi=180)
    plt.close(fig)
    (args.output / "selection.json").write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
