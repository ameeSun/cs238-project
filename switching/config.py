"""Strict, serializable experiment configuration."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class EpisodeSeed:
    environment: int
    exploration: int
    schedule: int


@dataclass(frozen=True)
class Condition:
    name: str
    kind: str
    agents: Tuple[str, ...]
    interval: int = 1000
    balanced: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name or any(not isinstance(a, str) or not a for a in self.agents):
            raise ValueError("Conditions require nonempty names and controller identities")
        if type(self.balanced) is not bool:
            raise ValueError("balanced must be a boolean")
        if self.kind not in {"solo", "single", "periodic", "random", "paired"}:
            raise ValueError(f"Unknown condition: {self.kind}")
        count = 1 if self.kind == "solo" else 2
        if len(self.agents) != count:
            raise ValueError(f"{self.kind} needs {count} controller identities")
        if type(self.interval) is not int or self.interval < 1:
            raise ValueError("Switching intervals must be positive integer decisions")
        if self.kind in {"solo", "paired"} and self.balanced:
            raise ValueError("Use explicit source directions for solo/paired conditions")


@dataclass(frozen=True)
class Experiment:
    game: str
    split: str
    seeds: Tuple[EpisodeSeed, ...]
    conditions: Tuple[Condition, ...]
    epsilon: float = 0.001
    tau: int = 1000
    horizon: int = 1000
    event_window: int = 10
    max_frames: int = 108000
    trace: bool = True
    observation_stride: int = 0
    def __post_init__(self) -> None:
        if not isinstance(self.game, str) or not self.game:
            raise ValueError("game must be a nonempty string")
        if type(self.trace) is not bool:
            raise ValueError("trace must be a boolean")
        if self.split not in {"pilot", "calibration", "final"}:
            raise ValueError("split must be pilot, calibration, or final")
        if type(self.epsilon) not in (int, float) or not math.isfinite(self.epsilon) or not 0 <= self.epsilon <= 1:
            raise ValueError("epsilon must lie in [0, 1]")
        for value in (self.tau, self.horizon, self.event_window, self.max_frames):
            if type(value) is not int or value < 1:
                raise ValueError("Times and frame limits must be positive integers")
        if type(self.observation_stride) is not int or self.observation_stride < 0:
            raise ValueError("observation_stride must be a nonnegative integer")
        if not self.seeds or not self.conditions:
            raise ValueError("At least one seed and condition are required")
        if len({s.environment for s in self.seeds}) != len(self.seeds):
            raise ValueError("Environment seeds must be unique within a split")
        if len({c.name for c in self.conditions}) != len(self.conditions):
            raise ValueError("Condition names must be unique")
        for seed in self.seeds:
            for value in asdict(seed).values():
                if type(value) is not int or not 0 <= value < 2**31:
                    raise ValueError("Seeds must be integers in [0, 2**31)")

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Experiment":
        values = dict(raw)
        values["seeds"] = tuple(EpisodeSeed(**s) for s in values["seeds"])
        values["conditions"] = tuple(Condition(**dict(c, agents=tuple(c["agents"])))
                                     for c in values["conditions"])
        return cls(**values)

    @classmethod
    def load(cls, path: Path) -> "Experiment":
        return cls.from_dict(json.loads(path.read_text()))

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Checkpoint:
    identity: str
    game: str
    training_seed: int
    path: str
    sha256: str
    source: str
    step: Optional[int] = None
    algorithm: str = "DQN"
    protocol: str = "modern"
    copy_of: Optional[str] = None

    def __post_init__(self) -> None:
        if type(self.training_seed) is not int or self.training_seed < 0:
            raise ValueError("Training seeds must be nonnegative integers identifying distinct runs")
        if self.step is not None and (type(self.step) is not int or self.step < 0):
            raise ValueError("Checkpoint steps must be nonnegative integers")

    def verify(self) -> str:
        if self.algorithm != "DQN" or self.protocol != "modern":
            raise ValueError("Primary evaluation requires modern DQN checkpoints")
        path = Path(self.path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != self.sha256:
            raise ValueError(f"Checkpoint hash mismatch: {self.identity}")
        return digest


def load_checkpoints(path: Path) -> Dict[str, Checkpoint]:
    raw = json.loads(path.read_text())
    entries: List[Checkpoint] = [Checkpoint(**entry) for entry in raw["checkpoints"]]
    if len({c.identity for c in entries}) != len(entries):
        raise ValueError("Checkpoint identities must be unique")
    checkpoints = {c.identity: c for c in entries}
    for alias, original in raw.get("identical_policy_aliases", {}).items():
        if alias in checkpoints or original not in checkpoints:
            raise ValueError("Invalid or duplicate identical-policy alias")
        checkpoints[alias] = replace(checkpoints[original], identity=alias, copy_of=original)
    return checkpoints
