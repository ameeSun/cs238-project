"""Capture wrapper state and every loaded external evaluation RNG."""

import copy
import random
import sys
from dataclasses import dataclass
from typing import Any, Dict, Protocol


RESTORE_METHOD = "seed-action-replay-v1"


class Environment(Protocol):
    def reset(self) -> Any: ...
    def step(self, action: int) -> Any: ...
    def capture(self) -> Any: ...
    def restore(self, state: Any) -> None: ...
    def status(self) -> Dict[str, Any]: ...
    def close(self) -> None: ...


def seed_external(seed: int) -> None:
    random.seed(seed)
    if "numpy" in sys.modules:
        sys.modules["numpy"].random.seed(seed)
    if "torch" in sys.modules:
        torch = sys.modules["torch"]
        torch.manual_seed(seed)
        if torch.cuda.is_initialized():
            torch.cuda.manual_seed_all(seed)


def capture_randomness() -> Dict[str, Any]:
    states: Dict[str, Any] = {"python": random.getstate()}
    if "numpy" in sys.modules:
        states["numpy"] = sys.modules["numpy"].random.get_state()
    if "torch" in sys.modules:
        torch = sys.modules["torch"]
        states["torch"] = torch.get_rng_state().clone()
        if torch.cuda.is_initialized():
            states["cuda"] = torch.cuda.get_rng_state_all()
    return states


def restore_randomness(states: Dict[str, Any]) -> None:
    random.setstate(states["python"])
    if "numpy" in states:
        sys.modules["numpy"].random.set_state(states["numpy"])
    if "torch" in states:
        torch = sys.modules["torch"]
        torch.set_rng_state(states["torch"])
        if "cuda" in states:
            torch.cuda.set_rng_state_all(states["cuda"])


@dataclass
class Snapshot:
    environment: Any
    observation: Any
    randomness: Dict[str, Any]
    decision: int

    @classmethod
    def capture(cls, env: Environment, observation: Any, decision: int) -> "Snapshot":
        return cls(env.capture(), copy.deepcopy(observation), capture_randomness(), decision)

    def restore(self, env: Environment) -> Any:
        env.restore(self.environment)
        restore_randomness(self.randomness)
        return copy.deepcopy(self.observation)
