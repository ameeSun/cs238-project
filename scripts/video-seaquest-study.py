"""Replay declared illustrative paired cases, verifying every saved action outcome.

For each direction and each nonzero sign, choose the observed effect nearest the
median among effects of that sign; ties use source episode ID. This presentation
rule was written during collection without inspecting different-policy outcomes.
It is illustrative conditional selection, not another confirmatory analysis.
"""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def select(rows, agents):
    selected = []
    for source in agents:
        for receiver in agents:
            if source == receiver:
                continue
            eligible = [r for r in rows if r["source"] == source]
            for sign, name in ((-1, "negative"), (1, "positive")):
                candidates = [(r["outcomes"][receiver]["return_"] - r["outcomes"][source]["return_"], r) for r in eligible]
                candidates = [(d, r) for d, r in candidates if d * sign > 0]
                if not candidates:
                    continue
                median = statistics.median(d for d, _ in candidates)
                delta, row = min(candidates, key=lambda p: (abs(p[0] - median), p[1]["episode_id"]))
                selected.append(dict(episode_id=row["episode_id"], source=source, receiver=receiver,
                    sign=name, delta=delta, oxygen_context=row["oxygen_context"],
                    source_return=row["outcomes"][source]["return_"], receiver_return=row["outcomes"][receiver]["return_"],
                    sign_cohort_episodes=len(candidates), sign_cohort_median=median, shard=row["shard"],
                    environment_seed=row["seeds"]["environment"]))
    return selected


def replay(original, metadata, case, rows, branch):
    from switching.policies import ALEEnvironment
    from switching.runner import observation_hash

    env = ALEEnvironment(original, "Seaquest", case["environment_seed"], metadata["configuration"]["max_frames"])
    prefix = [r for r in rows if r["type"] == "step" and r.get("phase") == "prefix"]
    continuation = [r for r in rows if r["type"] == "step" and r.get("branch") == branch and r.get("phase") != "prefix"]
    frames, rewards, info = [], [0.0], [None]
    try:
        if env.metadata() != metadata["environment"]:
            raise ValueError("Example environment differs from collection")
        env.reset()
        for r in prefix + continuation:
            if r is continuation[0]:
                frames.append(env.rgb().copy())
            observation, reward, done, _ = env.step(r["action"])
            status = env.status()
            if (observation_hash(observation) != r["observation_sha256"] or reward != r["reward"] or done != r["done"]
                    or any(status[k] != r[k] for k in ("frames", "lives", "termination_reason"))):
                raise ValueError("Example replay diverged")
            if r.get("phase") != "prefix":
                frames.append(env.rgb().copy())
                rewards.append(rewards[-1] + reward)
                info.append(dict(action=r["action"], lives=r["lives"], done=r["done"]))
        expected = case["source_return"] if branch == case["source"] else case["receiver_return"]
        if rewards[-1] != expected or len(frames) != len(continuation) + 1:
            raise ValueError("Video continuation differs from indexed outcome")
    finally:
        env.close()
    return frames, rewards, info


def main():
    import imageio.v2 as imageio
    import numpy as np
    from PIL import Image, ImageDraw
    from switching.policies import load_upstream

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/seaquest-switching-final"))
    parser.add_argument("--output", type=Path, default=Path("results/seaquest-switching-videos"))
    parser.add_argument("--index", type=Path, default=Path("data/seaquest-switching-final/examples.json"))
    parser.add_argument("--wait", action="store_true", help="Wait for the already-running fixed collection to complete")
    args = parser.parse_args()
    if args.wait:
        deadline = time.monotonic() + 21600
        while True:
            try:
                pending = json.loads((args.source / "run.json").read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                pending = {}
            if pending.get("status") == "failed":
                raise ValueError("Collection failed; no final video export: " + pending.get("error", ""))
            if pending.get("status") == "complete":
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("Collection did not finish before the video wait limit")
            time.sleep(10)
    metadata = json.loads((args.source / "run.json").read_text())
    if metadata["status"] != "complete":
        raise ValueError("Require completed collection")
    rows = [json.loads(line) for line in (args.source / "paired.jsonl").read_text().splitlines()]
    if digest(args.source / "paired.jsonl") != metadata["output_sha256"]["paired.jsonl"]:
        raise ValueError("Indexed outcomes changed")
    cases = select(rows, metadata["configuration"]["agents"])
    args.output.mkdir(parents=True, exist_ok=False)
    original = load_upstream(Path("third_party/atari-agents"))
    cache = {}
    for case in cases:
        path = args.source / case["shard"] / "records.jsonl"
        if str(path) not in cache:
            if digest(path) != metadata["output_sha256"][str(path.relative_to(args.source))]:
                raise ValueError("Selected raw trace changed")
            selected_ids = {c["episode_id"] for c in cases if c["shard"] == case["shard"]}
            with path.open() as stream:
                for line in stream:
                    row = json.loads(line)
                    if row["episode_id"] in selected_ids:
                        cache.setdefault(row["episode_id"], []).append(row)
            cache[str(path)] = True
        saved = cache[case["episode_id"]]
        left = replay(original, metadata, case, saved, case["source"])
        right = replay(original, metadata, case, saved, case["receiver"])
        if not np.array_equal(left[0][0], right[0][0]):
            raise ValueError("Comparison panels do not begin at identical RGB state")
        name = f"{case['source']}-to-{case['receiver']}-{case['sign']}-{case['environment_seed']}"
        output = args.output / (name + ".mp4")
        def panel(t):
            canvas = Image.new("RGB", (328, 252), "#f4f4f4")
            draw = ImageDraw.Draw(canvas)
            for x, data, policy, role in ((2, left, case["source"], "Continue"), (166, right, case["receiver"], "Handoff")):
                index = min(t, len(data[0]) - 1)
                draw.text((x, 1), f"{role}: {policy}", fill="black")
                draw.text((x, 12), f"d={index} R={data[1][index]:.0f}", fill="black")
                canvas.paste(Image.fromarray(data[0][index]), (x, 25))
                if data[2][index] and data[2][index]["done"]:
                    draw.text((x, 237), "GAME OVER (held frame)", fill="#b2182b")
                else:
                    draw.text((x, 237), "15 decisions/second", fill="black")
            return canvas.resize((984, 756), Image.Resampling.NEAREST)
        with imageio.get_writer(str(output), fps=15, macro_block_size=2, codec="libx264", quality=6) as writer:
            for t in range(max(len(left[0]), len(right[0]))):
                writer.append_data(np.asarray(panel(t)))
        # A single early still is a navigation aid, not a replacement for the clip.
        still = args.output / (name + ".png")
        panel(min(100, max(len(left[0]), len(right[0])) - 1)).save(still)
        case.update(video=str(output), video_sha256=digest(output), still=str(still),
            verified_prefix_decisions=metadata["configuration"]["tau"],
            verified_continuation_decisions={case["source"]:len(left[0])-1, case["receiver"]:len(right[0])-1})
        print(json.dumps(dict(example=name, verified=True)), flush=True)
    args.index.parent.mkdir(parents=True, exist_ok=True)
    args.index.write_text(json.dumps(dict(
        selection="Within each direction and nonzero sign, effect nearest the sign-cohort median; tie by source episode ID",
        interpretation="Conditional descriptive illustrations, not representative prevalence or additional tests; frames verified by exact action replay",
        playback="One frame per agent decision at 15 fps; terminated panels hold their final frame and are marked",
        paired_results_sha256=digest(args.source / "paired.jsonl"), cases=cases), indent=2) + "\n")


if __name__ == "__main__":
    main()
