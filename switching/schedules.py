"""Decision zero is initial control; handoffs occur before decisions K, 2K, ..."""

import random
from typing import Tuple

from .config import Condition


class Schedule:
    def __init__(self, condition: Condition, seed: int, reverse: bool = False) -> None:
        self.condition = condition
        self.agents = tuple(reversed(condition.agents)) if reverse else condition.agents
        self.random = random.Random(seed)
        self.index = 0
        self.last_decision = -1

    def controller(self, decision: int) -> str:
        if decision != self.last_decision + 1:
            raise ValueError("Schedules must be advanced once per decision in order")
        kind, interval = self.condition.kind, self.condition.interval
        if kind == "single":
            self.index = int(decision >= interval)
        elif kind == "periodic":
            self.index = (decision // interval) % 2
        elif kind == "random" and decision > 0:
            # Bernoulli hazard 1/K gives geometric dwell times with mean K.
            if self.random.random() < 1 / interval:
                self.index = 1 - self.index
        self.last_decision = decision
        return self.agents[self.index]

    def getstate(self) -> Tuple[object, int, int]:
        return self.random.getstate(), self.index, self.last_decision

    def setstate(self, state: Tuple[object, int, int]) -> None:
        rng, self.index, self.last_decision = state
        self.random.setstate(rng)  # type: ignore[arg-type]
