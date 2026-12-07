"""Read-only verified action replay of the completed serve-controlled study."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import load_checkpoints
from .policies import ALEEnvironment, TorchPolicy, dependency_report, load_upstream
from .runner import observation_hash
from .state_analysis import episode_groups


def movement(action: int) -> int:
    return {0: 0, 1: 0, 2: 1, 3: -1}[action]


class Approaches:
    """One nonoverlapping event per observed descent into the lower court."""

    def __init__(self, threshold: int = 140, large_gap: int = 24) -> None:
        self.threshold, self.large_gap = threshold, large_gap
        self.previous: Optional[Dict[str, Any]] = None
        self.pending: Optional[Dict[str, Any]] = None
        self.events: List[Dict[str, Any]] = []

    def close(self, outcome: str, decision: int) -> None:
        if self.pending is not None:
            self.events.append(dict(self.pending, outcome=outcome, end_decision=decision))
            self.pending = None

    def update(self, point: Dict[str, Any]) -> None:
        old = self.previous
        if old is not None:
            if point["lives"] < old["lives"]:
                self.close("life_loss", point["decision"])
            elif old["present"] and point["present"]:
                dy = point["y"] - old["y"]
                if self.pending is not None:
                    if dy < 0 and point["y"] >= self.threshold:
                        self.close("rebound", point["decision"])
                    elif point["y"] < self.threshold:
                        self.close("censored", point["decision"])
                if old["y"] < self.threshold <= point["y"] and dy > 0 and self.pending is None:
                    gap = abs(point["x"] + 1 - point["paddle_center"])
                    self.pending = dict(start_decision=point["decision"], initial_gap=gap,
                                        large_gap=gap > self.large_gap)
        self.previous = point


def replay(rows: List[Dict[str, Any]], original: Any, policies: Dict[str, TorchPolicy],
           settings: Dict[str, Any], output: Path) -> Dict[str, Any]:
    import numpy as np
    context = rows[0]
    steps = [r for r in rows if r["type"] == "step"]
    summaries = [r for r in rows if r["type"] == "episode"]
    if len(summaries) != 1 or not steps:
        raise ValueError("Expected one complete full-game episode")
    env = ALEEnvironment(original, "Breakout", context["seeds"]["environment"], 108000)
    detector = Approaches(settings["lower_court_y"], settings["large_initial_gap_pixels"])
    counts = dict(active_decisions=0, reversals=0, movement_samples=0,
                  greedy_samples=0, greedy_disagreements=0, movement_disagreements=0,
                  paddle_pixel_checks=0, paddle_pixel_matches=0)
    telemetry = []
    last_motion = 0
    try:
        obs = env.reset()
        initial_lives = env.status()["lives"]
        done = False
        for decision, row in enumerate(steps):
            if done or row["decision"] != decision or row["phase"] != "full":
                raise ValueError("Noncontiguous full-game trace")
            ram = env.wrapped.ale.getRAM()
            x, y, paddle = int(ram[99]) - 49, int(ram[101]) + 9, int(ram[72]) - 39
            present = 0 < int(ram[101]) <= 187
            status = env.status()
            point = dict(decision=decision, x=x, y=y, present=present,
                         paddle_center=paddle, lives=status["lives"])
            detector.update(point)
            counts["active_decisions"] += int(present)
            g0 = g2 = -1
            if decision % settings["policy_sample_stride"] == 0:
                # Check the default-width RAM paddle location against rendered pixels.
                screen = env.rgb()
                red = (screen[190] == [200, 72, 72]).all(axis=-1)
                # The right boundary at x=152..159 is also red; exclude walls.
                pixels = np.flatnonzero(red[8:152]) + 8
                counts["paddle_pixel_checks"] += 1
                if len(pixels) and abs((pixels[0] + pixels[-1] + 1) / 2 - paddle) <= 1:
                    counts["paddle_pixel_matches"] += 1
                if present:
                    g0, g2 = (policies[a].greedy(obs) for a in ("seed0", "seed2"))
                    counts["greedy_samples"] += 1
                    counts["greedy_disagreements"] += int(g0 != g2)
                    counts["movement_disagreements"] += int(movement(g0) != movement(g2))
            old_paddle = paddle
            obs, reward, done, _ = env.step(row["action"])
            after = env.status()
            if (observation_hash(obs) != row["observation_sha256"] or reward != row["reward"]
                    or done != row["done"] or any(after[k] != row[k] for k in ("frames", "lives"))):
                raise ValueError("Saved-action replay diverged: " + context["episode_id"] + ":" + str(decision))
            delta = int(env.wrapped.ale.getRAM()[72]) - 39 - old_paddle
            motion = (delta > 0) - (delta < 0)
            if present:
                counts["movement_samples"] += int(motion != 0)
                counts["reversals"] += int(motion * last_motion < 0)
            last_motion = motion if present and after["lives"] == status["lives"] else 0
            telemetry.append([decision, x, y, paddle, int(present), status["lives"], row["action"], reward, g0, g2])
        # Include the final post-action state, so a terminal life loss is counted.
        ram = env.wrapped.ale.getRAM()
        detector.update(dict(decision=len(steps), x=int(ram[99])-49, y=int(ram[101])+9,
                             paddle_center=int(ram[72])-39, present=0 < int(ram[101]) <= 187,
                             lives=env.status()["lives"]))
        detector.close("censored", len(steps))
        if not done or sum(r[7] for r in telemetry) != summaries[0]["return_"]:
            raise ValueError("Replay did not reproduce complete episode return")
        slug = context["episode_id"].replace(":", "_")
        np.savez_compressed(output / "telemetry" / (slug + ".npz"), rows=np.asarray(telemetry),
                            columns=np.asarray(["decision", "ball_x", "ball_y", "paddle_center", "present", "lives", "action", "reward", "greedy0", "greedy2"]))
        return dict(episode_id=context["episode_id"], condition=context["condition"],
                    seed=context["seeds"]["environment"], reversed=context["reversed"],
                    return_=summaries[0]["return_"], decisions=len(steps), verified_decisions=len(steps),
                    life_losses=initial_lives-env.status()["lives"],
                    forced_serve_decisions=summaries[0]["forced_serve_decisions"],
                    **counts, approaches=detector.events)
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, default=Path("configs/breakout-frequency-inspection.json"))
    parser.add_argument("--output", type=Path, default=Path("results/breakout-frequency-inspection-verified"))
    args = parser.parse_args()
    import torch
    torch.set_num_threads(1)
    settings = json.loads(args.settings.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "telemetry").mkdir(exist_ok=True)
    completed = set()
    result_path = args.output / "episodes.jsonl"
    if result_path.exists():
        completed = {r["episode_id"] for r in map(json.loads, result_path.read_text().splitlines())}
    provenance = dict(settings=settings, settings_sha256=hashlib.sha256(args.settings.read_bytes()).hexdigest(),
                      code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), dependencies=dependency_report())
    metadata = args.output / "replay.json"
    if metadata.exists() and json.loads(metadata.read_text()) != provenance:
        raise ValueError("Existing replay output has different provenance")
    metadata.write_text(json.dumps(provenance, indent=2) + "\n")
    original = load_upstream(Path("third_party/atari-agents"))
    checkpoints = load_checkpoints(Path("configs/checkpoints.json"))
    policies = {a: TorchPolicy(original, checkpoints[a], 4) for a in ("seed0", "seed2")}
    conditions = ["seed0", "seed2", "periodic-1", "periodic-10", "periodic-100", "periodic-1000"]
    with result_path.open("a", buffering=1) as stream:
        for rows in episode_groups(Path(settings["source"]), conditions):
            if not settings["seed_min"] <= rows[0]["seeds"]["environment"] <= settings["seed_max"]:
                continue
            if rows[0]["episode_id"] in completed:
                continue
            result = replay(rows, original, policies, settings, args.output)
            stream.write(json.dumps(result) + "\n")
            completed.add(result["episode_id"])
            if len(completed) % 25 == 0:
                print(json.dumps(dict(episodes=len(completed), latest=result["episode_id"])), flush=True)


if __name__ == "__main__":
    main()
