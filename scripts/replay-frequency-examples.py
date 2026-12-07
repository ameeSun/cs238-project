"""Export emulator frames for the analysis script's declared example selection."""

import argparse
import json
from pathlib import Path

import numpy as np

from switching.policies import ALEEnvironment, load_upstream
from switching.runner import observation_hash
from switching.state_analysis import episode_groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    examples = json.loads(args.examples.read_text())
    selected = {e["episode_id"] for e in examples}
    original = load_upstream(Path("third_party/atari-agents"))
    args.output.mkdir(parents=True, exist_ok=True)
    for rows in episode_groups(Path("results/breakout-serve-frequency-final/records.jsonl"), ["periodic-1", "periodic-100"]):
        context = rows[0]
        if context["episode_id"] not in selected:
            continue
        events = [e["event"] for e in examples if e["episode_id"] == context["episode_id"]]
        maximum = max(e["end_decision"] for e in events)
        env = ALEEnvironment(original, "Breakout", context["seeds"]["environment"])
        clips = [[] for _ in events]
        decisions = [[] for _ in events]
        try:
            env.reset()
            for row in rows:
                if row["type"] != "step":
                    continue
                d = row["decision"]
                for j, event in enumerate(events):
                    if max(0, event["start_decision"]-8) <= d <= event["end_decision"]:
                        clips[j].append(env.rgb())
                        decisions[j].append(d)
                if d >= maximum:
                    break
                obs, reward, done, _ = env.step(row["action"])
                status = env.status()
                if (observation_hash(obs) != row["observation_sha256"] or reward != row["reward"]
                        or done != row["done"] or any(status[k] != row[k] for k in ("frames", "lives"))):
                    raise ValueError("Example replay diverged")
            for event, clip, indices in zip(events, clips, decisions):
                filename = context["episode_id"].replace(":", "_") + "_" + event["outcome"] + ".npz"
                np.savez_compressed(args.output / filename, frames=np.asarray(clip), decisions=np.asarray(indices))
        finally:
            env.close()
        selected.remove(context["episode_id"])
        if not selected:
            break
    if selected:
        raise ValueError("Missing selected episodes")


if __name__ == "__main__":
    main()
