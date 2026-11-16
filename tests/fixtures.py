"""A stochastic shared-history game for runner behavioral tests, not an Atari substitute."""

import copy
import random
from typing import Any, Dict, List


class Game:
    def __init__(self, seed: int, length: int = 12) -> None:
        self.rng = random.Random(seed)
        self.length = length
        self.time = 0
        self.last_action = 0
        self.history = [0, 0, 0, 0]
        self.lives = 3

    def reset(self) -> List[int]:
        return list(self.history)

    def step(self, action: int) -> Any:
        effective = self.last_action if self.rng.random() < 0.25 else action
        self.last_action = effective
        self.time += 1
        self.history = self.history[1:] + [effective * 100 + self.time]
        if self.time in {5, 9}:
            self.lives -= 1
        reward = 5 if effective else -2
        return list(self.history), reward, self.time >= self.length, {"true_reward": reward}

    def capture(self) -> Dict[str, Any]:
        return copy.deepcopy(self.__dict__)

    def restore(self, state: Dict[str, Any]) -> None:
        self.__dict__ = copy.deepcopy(state)

    def status(self) -> Dict[str, Any]:
        return {"frames": 4 * self.time, "lives": self.lives,
                "termination_reason": "game_over" if self.time >= self.length else None}

    def close(self) -> None:
        pass


class Policy:
    def __init__(self, action: int) -> None:
        self.action = action

    def act(self, observation: Any, epsilon: float) -> int:
        return random.randrange(2) if random.random() < epsilon else self.action

    def greedy(self, observation: Any) -> int:
        return self.action


class MemorySink:
    def __init__(self, metadata=None) -> None:
        self.records: List[Dict[str, Any]] = []
        self.metadata = metadata or {}

    def emit(self, record: Dict[str, Any]) -> None:
        self.records.append(copy.deepcopy(dict(self.metadata, **record)))
