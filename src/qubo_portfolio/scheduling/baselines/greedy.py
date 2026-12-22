"""Greedy (paper, Sec. 5 "Baselines": jobs placed one at a time, the job that loses most if it misses its best device type
first), as the run did it (`allocation_controls.hardware_aware_greedy`, policy `greedy`), and the local search's start from the
greedy plan (`copies_explore/start_test.py`, start `greedy`; not printed in the paper).
"""
import hashlib
from collections.abc import Sequence
from dataclasses import replace
from typing import Protocol, runtime_checkable

import numpy as np

from ..problem import Batch, Call, Planned, Planner, PredictedValue, Prediction, calls, plan_of
from .steps import OwnEnd, masked, own_end_of, planned_n, point_values

SEED = 0


def instance_order(names: Sequence[str], seed: int = SEED) -> list[int]:
    """The run's outcome-independent priority of the jobs: by sha256 of "<seed>:<name>", then the name."""
    if len(set(names)) != len(names):
        raise ValueError("a batch must hold distinct instances")
    return sorted(range(len(names)), key=lambda p: (hashlib.sha256(f"{seed}:{names[p]}".encode()).digest(), names[p]))


def hardware_aware_greedy(scores: np.ndarray, names: Sequence[str], device_types: Sequence[str],
                          seed: int = SEED) -> list[tuple[int, int]] | None:
    """scores (jobs, configurations, devices), infinity where not admissible; one job per device. Repeatedly, among the jobs
    left (in `instance_order`), the job of largest priority, the second-best minus the best of its best scores per available
    device type (infinity with one finite type; ties to the earlier job), takes its cheapest available (configuration, device),
    ties to the lower configuration, then device. Returns per job (configuration, device); None at a dead end (a job with no
    finite score left), where the run gave no plan."""
    scores = np.asarray(scores, float)
    J, _, D = scores.shape
    if J != D:
        raise ValueError("greedy places one job per device")
    remaining = instance_order(names, seed)
    available = np.ones(D, bool)
    out: list[tuple[int, int]] = [(-1, -1)] * J
    while remaining:
        free = np.flatnonzero(available)
        types = sorted({device_types[int(d)] for d in free})
        priority = {}
        for p in remaining:
            by_type = sorted(min(float(scores[p, :, d].min()) for d in free if device_types[int(d)] == t) for t in types)
            finite = [v for v in by_type if np.isfinite(v)]
            if not finite:
                return None
            priority[p] = finite[1] - finite[0] if len(finite) > 1 else np.inf
        p = max(remaining, key=priority.__getitem__)
        costs = np.where(available[None, :], scores[p], np.inf)
        c, d = np.unravel_index(np.argmin(costs), costs.shape)
        out[p] = (int(c), int(d))
        available[d] = False
        remaining.remove(p)
    return out


def one_call_plan(batch: Batch, assignment: list[tuple[int, int]], budgets: Sequence[float], own_end: OwnEnd | None,
                  own_length_cap: bool) -> dict[str, list[Call]]:
    """{job: [its call]}: job j on (configuration, device) assignment[j] for the longest N within budgets[j] (`planned_n`)."""
    out = {}
    for j, (c, d) in enumerate(assignment):
        job, conf = batch.jobs[j], batch.configurations[c]
        out[job] = [Call(d, conf, planned_n(batch, j, c, budgets[j], own_end_of(own_end, own_length_cap, job, conf)))]
    return out


class HardwareAwareGreedy(Planner):
    """The greedy baseline on the point values at B' (`steps.point_values`); each job one call, the longest that fits B' (at most
    its own profile's end under `own_length_cap`, as run: F1). Planned: the largest point value of the chosen pairs, and each
    job's."""

    name = "greedy"

    def __init__(self, own_end: OwnEnd | None = None, own_length_cap: bool = True, seed: int = SEED) -> None:
        self.own_end, self.own_length_cap, self.seed = own_end, own_length_cap, seed

    def plan(self, batch: Batch, prediction: Prediction) -> Planned:
        values = point_values(batch, prediction)
        assignment = hardware_aware_greedy(masked(batch, values), batch.jobs, batch.devices, self.seed)
        if assignment is None:
            raise ValueError("greedy: a job has no admissible device left (the run gave no plan)")
        plan = one_call_plan(batch, assignment, [batch.planning_ms] * len(batch.jobs), self.own_end, self.own_length_cap)
        chosen = {job: float(values[j, c]) for j, (job, (c, _)) in enumerate(zip(batch.jobs, assignment))}
        return Planned(plan_of(plan), max(chosen.values()), chosen)


@runtime_checkable
class KnotValue(PredictedValue, Protocol):
    """q-hat kept at knots U with values V (`WeightedMeanValue`)."""
    U: np.ndarray
    V: np.ndarray


def least_knot(value: PredictedValue, N: int) -> int:
    """The least knot of q-hat whose running minimum reaches q-hat's best value within N, at most N (N itself if none)."""
    if not isinstance(value, KnotValue):
        raise TypeError("the greedy start reads q-hat at its knots (U, V)")
    v, _ = value.best(N)
    m = np.flatnonzero(np.minimum.accumulate(value.V) <= v)
    return min(int(value.U[m[0]]), N) if len(m) else N


class GreedyStart(Planner):
    """The local search's start from the greedy plan (the run's `copies_from_greedy`): the greedy planned at `planning_ms` (the
    greedy policy's own B', as run; None: the batch's B'), each call then shortened to the least knot of its q-hat reaching the
    best predicted value within its N."""

    name = "greedy_start"

    def __init__(self, greedy: HardwareAwareGreedy, planning_ms: float | None = None) -> None:
        self.greedy, self.planning_ms = greedy, planning_ms

    def plan(self, batch: Batch, prediction: Prediction) -> Planned:
        own = batch if self.planning_ms is None else replace(batch, planning_ms=float(self.planning_ms))
        g = self.greedy.plan(own, prediction)
        out = {job: [Call(x.device, x.configuration, least_knot(prediction.value(job, x.configuration), x.N))
                     for x in calls(g.plan, job)] for job in batch.jobs}
        return Planned(plan_of(out), g.value, g.job_values)
