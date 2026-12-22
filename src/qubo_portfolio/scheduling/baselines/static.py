"""The static time-shared portfolio (paper, Sec. 5 "Baselines"; design note 19): one configuration per device, fixed for a layout
and deadline, and one of two sharing patterns. It predicts call times but no values; its recipe is chosen on training batches
(fitting/static_portfolio.py)."""
from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..problem import LOAD_TOL, Batch, Call, Planned, Planner, Prediction, plan_of
from ..shared import longest_call

PATTERNS = ("one", "all")   # the run's order


@dataclass(frozen=True)
class Recipe:
    """pattern `all`: every job one call on every device, each with the share B'/J. `one`: job j one call on device j mod D, with
    the share B'/ceil(J/D) (all of B' when there are no more jobs than devices). configurations: one per device."""
    pattern: str
    configurations: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.pattern not in PATTERNS:
            raise ValueError(f"no pattern {self.pattern!r}; known: {PATTERNS}")

    @property
    def name(self) -> str:
        """The run's name, e.g. `all:tabu/CPU|bSB/CUDA`."""
        return f"{self.pattern}:{'|'.join(self.configurations)}"

    @classmethod
    def parse(cls, name: str) -> Recipe:
        pattern, configurations = name.split(":")
        return cls(pattern, tuple(configurations.split("|")))


def recipes(device_types: Sequence[str], configurations: Mapping[str, str]) -> list[Recipe]:
    """Every pattern with every choice of one configuration per device; configurations: {name: device type}."""
    per_device = [[c for c, t in configurations.items() if t == d] for d in device_types]
    return [Recipe(p, cs) for p in PATTERNS for cs in itertools.product(*per_device)]


class StaticPortfolio(Planner):
    """Plans a batch by a recipe: each call the longest whose planned time fits its share, at most caps[configuration] iterations
    (the end of the algorithm's longest training profile); no call where the planned set-up exceeds the share. Reads no
    prediction. Planned: value 0 (none predicted)."""

    name = "static"

    def __init__(self, recipe: Recipe, caps: Mapping[str, int]) -> None:
        self.recipe, self.caps = recipe, caps

    def plan(self, batch: Batch, prediction: Prediction | None = None) -> Planned:
        J, D = len(batch.jobs), len(batch.devices)
        if len(self.recipe.configurations) != D:
            raise ValueError(f"{self.recipe.name} does not have one configuration per device of {batch.devices}")
        everywhere = self.recipe.pattern == "all"
        share = batch.planning_ms / (J if everywhere else math.ceil(J / D))
        out: dict[str, list[Call]] = {}
        for j, job in enumerate(batch.jobs):
            out[job] = []
            for d in range(D) if everywhere else (j % D,):
                configuration = self.recipe.configurations[d]
                c = batch.index[configuration]
                F, s = batch.setup_ms(j, c), batch.iteration_ms(j, c)
                if F <= share + LOAD_TOL:
                    out[job].append(Call(d, configuration, min(longest_call(share, F, s), self.caps[configuration])))
        return Planned(plan_of(out), 0.0)
