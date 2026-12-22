"""The objects of the scheduling problem (paper, Sec. 3 and 4): calls, plans, schedules, the batch a planner sees, and the
interfaces of predictions, planners and sequencers.

A plan says what each job runs (each job's calls as a sorted tuple, no order); a schedule says when (per device the sequence of its calls). A
planner sees only the batch and the predictions: nothing measured, nothing of a job's own profile. This package never imports
`execution` or `data`.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import Protocol

import numpy as np

RANK = 11        # a job reports the 11th lowest gap of its pooled draws (the 1% quantile of 1,024 runs)
LOAD_TOL = 1e-9  # a device's planned load fits B' up to this many ms


@dataclass(frozen=True, order=True)
class Call:
    """One call: configuration `configuration` on device `device` (position in the layout) for N iterations (N = 0: set-up only)."""
    device: int
    configuration: str
    N: int


Plan = dict[str, tuple[Call, ...]]   # job -> its calls, sorted (device, configuration, N), identical calls repeated; no order of
                                     # execution (the schedule says when); two plans with the same calls compare equal


def calls(plan: Plan, job: str) -> tuple[Call, ...]:
    """A job's calls in the canonical order (empty if the plan gives it none)."""
    return plan.get(job, ())


def plan_of(lists: Mapping[str, Iterable[Call]]) -> Plan:
    """A plan from {job: [Call, ...]}: each job's calls sorted into the canonical order."""
    return {j: tuple(sorted(cs)) for j, cs in lists.items()}


Launch = tuple[str, Call]   # (job, call)


@dataclass(frozen=True)
class Schedule:
    """When: per device of the layout its (job, call) pairs in the order they are launched, from start_ms (the decision time)."""
    start_ms: float
    devices: tuple[tuple[Launch, ...], ...]


@dataclass(frozen=True)
class Planned:
    """What a planner returns: the plan, and what it predicted for it."""
    plan: Plan                                               # the calls; the sequencer makes the schedule from it
    value: float                                             # the batch's predicted value (water level, or V-hat)
    job_values: dict[str, float] = field(default_factory=dict)
    counts: dict[str, object] = field(default_factory=dict)  # moves, transfers, the order the search took


@dataclass(frozen=True, eq=False)
class Batch:
    """Everything a planner may know about a batch.

    jobs: instance names; devices: the layout's device types; configurations: the portfolio's, in the run's order;
    accepts (configurations, devices): which device runs which configuration; F_hat, s_hat (jobs, configurations): predicted
    set-up and per-iteration ms; margins (configurations, 2): 1 + delta_F, 1 + delta_s; granularity (configurations,);
    zero_values (jobs,): the gap of the zero assignment; deadline_ms B and planning_ms B' = B - D-hat, the time of the devices.
    """
    jobs: tuple[str, ...]
    devices: tuple[str, ...]
    configurations: tuple[str, ...]
    accepts: np.ndarray
    F_hat: np.ndarray
    s_hat: np.ndarray
    margins: np.ndarray
    granularity: np.ndarray
    zero_values: np.ndarray
    deadline_ms: float
    planning_ms: float

    @property
    def decision_ms(self) -> float:
        """D-hat: the devices start when the decision is made."""
        return self.deadline_ms - self.planning_ms

    @cached_property
    def index(self) -> dict[str, int]:
        """{configuration: its position}."""
        return {c: i for i, c in enumerate(self.configurations)}

    def setup_ms(self, j: int, c: int) -> float:
        """Planned set-up F-hat (1 + delta_F) of job j on configuration index c."""
        return self.F_hat[j, c] * self.margins[c, 0]

    def iteration_ms(self, j: int, c: int) -> float:
        """Planned time per iteration s-hat (1 + delta_s)."""
        return self.s_hat[j, c] * self.margins[c, 1]

    def planned_ms(self, j: int, call: Call) -> float:
        """The planned time of a call of job j: F-hat (1 + delta_F) + N s-hat (1 + delta_s) (paper, Sec. 4.1)."""
        c = self.index[call.configuration]
        return self.setup_ms(j, c) + self.iteration_ms(j, c) * call.N

    def pairs(self) -> list[tuple[int, int]]:
        """The admissible (device, configuration index) pairs, device-major."""
        return [(d, c) for d in range(len(self.devices)) for c in range(len(self.configurations)) if self.accepts[c, d]]


class PredictedValue(Protocol):
    """q-hat of one job on one configuration (paper, Sec. 4): the weighted mean over the possible profiles of each one's value of
    one call of N iterations, q-hat(N) = sum_l w_l v_l({(a, d, N)}). Kept as knots, straight in log N between them, flat after
    `end`."""
    end: int                                                   # flat beyond this count

    def values(self, upto: int) -> np.ndarray: ...             # the values at N = 0 .. min(upto, end)

    def best(self, upto: int) -> tuple[float, int]: ...        # (smallest value over N <= upto, the largest N attaining it)


class PossibleProfiles(Protocol):
    """The possible profiles of one job: its neighbours' stored profiles with their weights (paper, Sec. 4.2)."""
    weights: np.ndarray                            # (L,), summing to 1

    def end(self, configuration: str) -> int: ...       # the last count of the longest of these profiles

    def lowest(self, configuration: str, Ns: np.ndarray) -> np.ndarray: ...   # (L, len(Ns), RANK): each profile's lowest gaps at the counts Ns

    def best_single(self, configuration: str, n: int) -> np.ndarray: ...  # (L,): each profile's best value of one call of at most n iterations


class Prediction(Protocol):
    def value(self, job: str, configuration: str) -> PredictedValue: ...

    def possible_profiles(self, job: str) -> PossibleProfiles: ...


class Planner(Protocol):
    name: str

    def plan(self, batch: Batch, prediction: Prediction) -> Planned: ...


class Sequencer(Protocol):
    def schedule(self, plan: Plan, batch: Batch) -> Schedule: ...
