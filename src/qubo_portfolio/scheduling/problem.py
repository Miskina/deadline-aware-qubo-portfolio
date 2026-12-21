"""The objects of the scheduling problem (paper, Sec. 3 and 4): calls, plans, schedules, the batch a planner sees, and the
interfaces of predictions, planners and sequencers.

A plan says what each job runs (calls with counts, no order); a schedule says when (per device the sequence of its calls). A
planner sees only the batch and the predictions: nothing measured, nothing of a job's own profile. This package never imports
`execution` or `data`.
"""
from collections import Counter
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


Plan = dict[str, Counter]   # job -> Counter[Call]: what each job runs; identical calls are counted, not ordered


def calls(plan, job):
    """The calls of a job in a canonical order (device, configuration, N), each repeated by its count. Not an execution order."""
    return [c for c in sorted(plan.get(job, Counter())) for _ in range(plan[job][c])]


def plan_of(lists):
    """A plan from {job: [Call, ...]}."""
    return {j: Counter(cs) for j, cs in lists.items()}


@dataclass(frozen=True)
class Schedule:
    """When: per device of the layout its (job, call) pairs in the order they are launched, from start_ms (the decision time)."""
    start_ms: float
    devices: tuple


@dataclass(frozen=True)
class PlanInfo:
    """What a planner reports beside its plan: its planned value (water level, or V-hat), per job its planned value, counts."""
    value: float
    job_values: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class Batch:
    """Everything a planner may know about a batch.

    jobs: instance names; devices: the layout's device types; configurations: the portfolio's, in the run's order;
    accepts (configurations, devices): which device runs which configuration; F_hat, s_hat (jobs, configurations): predicted
    set-up and per-iteration ms; margins (configurations, 2): 1 + delta_F, 1 + delta_s; granularity (configurations,);
    zero_values (jobs,): the gap of the zero assignment; deadline_ms B and planning_ms B' = B - D-hat, the time of the devices.
    """
    jobs: tuple
    devices: tuple
    configurations: tuple
    accepts: np.ndarray
    F_hat: np.ndarray
    s_hat: np.ndarray
    margins: np.ndarray
    granularity: np.ndarray
    zero_values: np.ndarray
    deadline_ms: float
    planning_ms: float

    @property
    def decision_ms(self):
        """D-hat: the devices start when the decision is made."""
        return self.deadline_ms - self.planning_ms

    @cached_property
    def index(self):
        """{configuration: its position}."""
        return {c: i for i, c in enumerate(self.configurations)}

    def setup_ms(self, j, c):
        """Planned set-up F-hat (1 + delta_F) of job j on configuration index c."""
        return self.F_hat[j, c] * self.margins[c, 0]

    def iteration_ms(self, j, c):
        """Planned time per iteration s-hat (1 + delta_s)."""
        return self.s_hat[j, c] * self.margins[c, 1]

    def planned_ms(self, j, call):
        """The planned time of a call of job j: F-hat (1 + delta_F) + N s-hat (1 + delta_s) (paper, Sec. 4.1)."""
        c = self.index[call.configuration]
        return self.setup_ms(j, c) + self.iteration_ms(j, c) * call.N

    def pairs(self):
        """The admissible (device, configuration index) pairs, device-major."""
        return [(d, c) for d in range(len(self.devices)) for c in range(len(self.configurations)) if self.accepts[c, d]]


class Curve(Protocol):
    """A predicted value (the weighted mean over the possible profiles) of one job on one configuration, per iteration count."""
    end: int                                       # the curve is flat beyond this count

    def head(self, n) -> np.ndarray: ...          # the values at N = 0 .. min(n, end)

    def best_upto(self, n) -> tuple: ...          # (smallest value over N <= n, the largest N attaining it)


class PossibleProfiles(Protocol):
    """The possible profiles of one job: its neighbours' stored profiles with their weights (paper, Sec. 4.2)."""
    weights: np.ndarray                            # (L,), summing to 1

    def end(self, configuration) -> int: ...       # the last count of the longest of these profiles

    def lowest(self, configuration, Ns) -> np.ndarray: ...   # (L, len(Ns), RANK): each profile's lowest gaps at the counts Ns

    def best_single(self, configuration, n) -> np.ndarray: ...  # (L,): each profile's best value of one call of at most n iterations


class Prediction(Protocol):
    def curves(self, job, configuration) -> Curve: ...

    def possible_profiles(self, job) -> PossibleProfiles: ...


class Planner(Protocol):
    name: str

    def plan(self, batch: Batch, prediction: Prediction) -> tuple: ...   # (Plan, Schedule | None, PlanInfo)


class Sequencer(Protocol):
    def schedule(self, plan: Plan, batch: Batch) -> Schedule: ...
