"""Select descriptive extremes and reproduce their saved requested-action traces."""

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from .config import Experiment
from .policies import ALEEnvironment, load_upstream
from .runner import observation_hash
from .study import file_hash
from .provenance import Panel


def examples(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for row in records:
        if row["type"] == "paired":
            groups[(Panel.from_record(row), row["source"], row["target"],
                    row["tau"], row["horizon"], row["epsilon"])].append(row)
    selected = []
    for group in groups.values():
        for label, candidates in (("largest_loss", [r for r in group if r["delta"] < 0]),
                                  ("largest_gain", [r for r in group if r["delta"] > 0])):
            if candidates:
                chosen = min(candidates, key=lambda r: (r["delta"] if label == "largest_loss" else -r["delta"], r["episode_id"]))
                selected.append(dict(chosen, selection=label,
                                     selection_caveat="Descriptive extreme, not a typical or independent outcome"))
    return selected


def replay_video(run_directory: Path, episode: str, branch: str, root: Path, output: Path) -> None:
    import imageio.v2 as imageio
    manifest = json.loads((run_directory / "run.json").read_text())
    if manifest["status"] != "complete" or file_hash(run_directory / "records.jsonl") != manifest["records_sha256"]:
        raise ValueError("Run is incomplete or its traces were modified")
    exp = Experiment.from_dict(manifest["configuration"])
    steps = []
    with (run_directory / "records.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if (row["type"] == "step" and row["episode_id"] == episode
                    and (row["phase"] in {"prefix", "full"} or row.get("branch") == branch)):
                steps.append(row)
    if not steps:
        raise ValueError("No saved action trace for the requested episode/branch")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    original = load_upstream(root)
    env = ALEEnvironment(original, exp.game, steps[0]["seeds"]["environment"], exp.max_frames)
    temporary = output.with_name(output.stem + ".partial" + output.suffix)
    if temporary.exists():
        raise FileExistsError(temporary)
    try:
        if env.metadata() != manifest["environment"]:
            raise ValueError("ROM or environment settings differ from the original run")
        env.reset()
        with imageio.get_writer(str(temporary), fps=15, macro_block_size=2) as raw_writer:
            writer: Any = raw_writer
            for row in steps:
                observation, reward, done, _ = env.step(row["action"])
                if observation_hash(observation) != row["observation_sha256"] or reward != row["reward"] or done != row["done"]:
                    raise RuntimeError("Video replay diverged from the saved trajectory")
                writer.append_data(env.rgb())
        temporary.replace(output)
    finally:
        env.close()
        if temporary.exists():
            temporary.unlink()
