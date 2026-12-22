"""The method of Módos et al. 2016 adapted to one common deadline (paper, App. C.2 `app:modos`; design note 18): pairs by finishing
time (`pairs_by_time`), then one common quality level for all jobs, then the spare time shared on the fixed pairs.

The paper's reading (the run's `within:share`): full quality is the best predicted value within B', and the common level is the
same share phi of each job's own improvement from its value at N = 0 to full quality.
"""
import numpy as np

from ..problem import LOAD_TOL, Batch, Planned, Planner, Prediction, calls
from ..waterfill import (LEVEL_TOL, OneCallProblem, Refinement, WaterLevel, all_pairs, calls_of, fix_pairs, job_regret,
                         leave_without_call, one_call_problem, running_minima, share_as_run)
from .pairs_first import full_quality, pairs_by_time

ROUNDS = 40   # bisection steps on phi


def counts_at_share(prob: OneCallProblem, batch: Batch, top: np.ndarray, phi: float) -> np.ndarray | None:
    """Per job the first N on its fixed pair whose predicted value has made the share phi of the improvement from N = 0 to
    top[j]; None if a job cannot or a device's planned load exceeds B'."""
    assert prob.pair is not None
    N, load = np.zeros(len(batch.jobs), int), np.zeros(len(batch.devices))
    for j, p in enumerate(prob.pair):
        m, (d, c) = prob.running_min[j][p], batch.pairs()[p]
        first = float(m[0])
        goal = first - phi * max(first - top[j], 0.0)
        N[j] = np.searchsorted(-m, -(goal + LEVEL_TOL), side="left")
        if N[j] == len(m):
            return None
        load[d] += 0.0 if N[j] == 0 and prob.idle[j] else batch.setup_ms(j, c) + batch.iteration_ms(j, c) * N[j]
    return N if (load <= max(batch.planning_ms, 0.0) + LOAD_TOL).all() else None


def largest_share(prob: OneCallProblem, batch: Batch, top: np.ndarray) -> np.ndarray | None:
    """The counts at the largest common share that fits every device, by bisection; None if not even phi = 0 fits."""
    full = counts_at_share(prob, batch, top, 1.0)
    if full is not None:
        return full
    best = counts_at_share(prob, batch, top, 0.0)
    if best is None:
        return None
    lo, hi = 0.0, 1.0
    for _ in range(ROUNDS):
        phi = (lo + hi) / 2
        N = counts_at_share(prob, batch, top, phi)
        if N is None:
            hi = phi
        else:
            lo, best = phi, N
    return best


def share_level(batch: Batch, prediction: Prediction) -> WaterLevel:
    """The plan at the largest common share, with water-filling's idle jobs: a job whose planned set-up exceeds B' on every pair is
    idle; while no share fits, the job with the longest smallest set-up becomes idle, and pairs and share are found again.
    `value` is the largest predicted regret of the plan (against the best pair within B'); `index` has no meaning here."""
    running_min = running_minima(batch, prediction, all_pairs)
    pairs, jobs = batch.pairs(), range(len(batch.jobs))
    setup = np.array([[batch.setup_ms(j, c) for _, c in pairs] for j in jobs])
    idle = np.zeros(len(batch.jobs), bool)
    for j in np.flatnonzero((setup > batch.planning_ms + LOAD_TOL).all(axis=1)):
        leave_without_call(running_min, idle, int(j), float(batch.zero_values[j]))
    while True:
        every = one_call_problem(running_min, idle)
        fixed = pairs_by_time(every, batch)
        value, _ = full_quality(every, batch)
        top = np.array([value[j, p] if np.isfinite(value[j, p]) else running_min[j][p][0] for j, p in enumerate(fixed)])
        prob = fix_pairs(every, fixed)
        N = largest_share(prob, batch, top)
        if N is not None:
            on = np.array([pairs[p][0] for p in fixed])
            per_device = lambda x: np.repeat(np.asarray(x)[:, None], len(batch.devices), axis=1)  # noqa: E731
            plan = calls_of(batch, prob, per_device(fixed), per_device(N), jobs, lambda j: int(on[j]))
            regret = max(float(prob.running_min[j][p][N[j]] - prob.reference[j]) for j, p in enumerate(fixed))
            return WaterLevel(plan, {job: int(on[j]) for j, job in enumerate(batch.jobs)},
                              frozenset(job for j, job in enumerate(batch.jobs) if idle[j]), regret, prob, len(prob.levels) - 1)
        if idle.all():
            raise RuntimeError("Módos: infeasible with every job idle")
        j = int(np.argmax(np.where(idle, -np.inf, setup.min(axis=1))))
        leave_without_call(running_min, idle, j, float(batch.zero_values[j]))


class Modos(Planner):
    """Módos et al. adapted: `share_level`, then the spare time shared on the fixed pairs by `share` (default: the run's rule)."""

    name = "modos"

    def __init__(self, share: Refinement = share_as_run) -> None:
        self.share = share

    def plan(self, batch: Batch, prediction: Prediction) -> Planned:
        level = share_level(batch, prediction)
        plan = self.share(level.plan, level, batch, prediction)
        regret = {job: job_regret(level, batch, prediction, j, calls(plan, job)) for j, job in enumerate(batch.jobs)}
        return Planned(plan, level.value, regret)
