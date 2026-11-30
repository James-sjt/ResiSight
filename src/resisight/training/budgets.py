"""Requested-retention schedules shared by every data-parallel rank.

The schedule depends only on the optimizer step, so all ranks train every step at
the same requested retention without communicating.

* :class:`ScheduledBudgets` draws among several ratios with fixed probabilities
  (a separate distribution during the first ``warmup_steps``). Within each window
  of ``window_size`` steps the counts follow the probabilities exactly
  (largest-remainder rounding) and their order is shuffled deterministically.
* :class:`FixedBudget` always returns one ratio.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Any


class ScheduledBudgets:
    def __init__(
        self,
        ratios: Sequence[float],
        *,
        probabilities: Sequence[float],
        warmup_probabilities: Sequence[float],
        warmup_steps: int,
        window_size: int,
        total_steps: int,
        key: int,
    ) -> None:
        self.ratios = tuple(float(value) for value in ratios)
        self.probabilities = tuple(float(value) for value in probabilities)
        self.warmup_probabilities = tuple(float(value) for value in warmup_probabilities)
        if not (len(self.ratios) == len(self.probabilities) == len(self.warmup_probabilities)):
            raise ValueError("Budget probabilities must match the ratios")
        if window_size <= 0 or total_steps <= 0 or warmup_steps < 0:
            raise ValueError("Invalid budget schedule dimensions")
        self.warmup_steps = int(warmup_steps)
        self.window_size = int(window_size)
        self.total_steps = int(total_steps)
        self.key = int(key)
        self._window_start: int | None = None
        self._window_schedule: list[int] = []

    def _probabilities(self, step: int) -> tuple[float, ...]:
        return self.warmup_probabilities if step < self.warmup_steps else self.probabilities

    def ratio(self, step: int) -> float:
        size = self.window_size
        window_start = (int(step) // size) * size
        if self._window_start != window_start or not self._window_schedule:
            probabilities = self._probabilities(min(window_start + size // 2, self.total_steps))
            exact = [probability * size for probability in probabilities]
            counts = [math.floor(value) for value in exact]
            order = sorted(range(len(exact)), key=lambda index: (exact[index] - counts[index], -index),
                           reverse=True)
            for index in order[: size - sum(counts)]:
                counts[index] += 1
            schedule = [index for index, count in enumerate(counts) for _ in range(count)]
            random.Random(self.key + window_start).shuffle(schedule)
            self._window_start = window_start
            self._window_schedule = schedule
        return self.ratios[self._window_schedule[int(step) - window_start]]


class FixedBudget:
    def __init__(self, ratio: float) -> None:
        self.ratios = (float(ratio),)

    def ratio(self, step: int) -> float:
        return self.ratios[0]


def budget_schedule_from_config(config: dict[str, Any]) -> ScheduledBudgets | FixedBudget:
    budgets = config["budgets"]
    if budgets["mode"] == "fixed":
        return FixedBudget(float(budgets["retention_ratio"]))
    schedule = budgets["schedule"]
    return ScheduledBudgets(
        budgets["retention_ratios"],
        probabilities=schedule["probabilities"],
        warmup_probabilities=schedule["warmup_probabilities"],
        warmup_steps=int(schedule["warmup_steps"]),
        window_size=int(schedule["window_size"]),
        total_steps=int(config["training"]["max_steps"]),
        key=int(config["training"]["seed"]),
    )


__all__ = ["FixedBudget", "ScheduledBudgets", "budget_schedule_from_config"]
