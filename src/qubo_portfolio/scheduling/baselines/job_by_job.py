"""Job by job (paper, Sec. 5 "Baselines": "job by job, jobs with more couplings first"), as the run did it
(`allocation_controls.independent_first_available` with `pipeline.size_order`, policy `indep_size`; with the hash order, policy
`indep`).
"""
from collections.abc import Mapping, Sequence

import numpy as np

from ..problem import Batch, Planned, Planner, Prediction, plan_of
from .greedy import SEED, instance_order, one_call_plan
from .steps import OwnEnd, masked, point_values


def rank_costs(values: np.ndarray) -> np.ndarray:
    """Each row's ranks as costs (0 = the lowest value), ties to the earlier column (stable mergesort, as run)."""
    return np.argsort(np.argsort(values, axis=-1, kind="mergesort"), axis=-1, kind="mergesort").astype(float)


def size_order(names: Sequence[str], couplings: Mapping[str, int]) -> list[int]:
    """Jobs with more couplings first, ties by name."""
    return sorted(range(len(names)), key=lambda p: (-couplings[names[p]], names[p]))


def independent_first_available(scores: np.ndarray, order: Sequence[int]) -> list[tuple[int, int]] | None:
    """scores (jobs, configurations, devices), infinity where not admissible; one job per device. Each job in `order` takes its
    cheapest (configuration, device) among the devices still free, ties to the lower configuration, then device. None at a dead
    end, where the run gave no plan."""
    scores = np.asarray(scores, float)
    J, _, D = scores.shape
    if J != D or sorted(order) != list(range(J)):
        raise ValueError("job by job places one job per device, every job once")
    available = np.ones(D, bool)
    out: list[tuple[int, int]] = [(-1, -1)] * J
    for p in order:
        costs = np.where(available[None, :], scores[p], np.inf)
        c, d = np.unravel_index(np.argmin(costs), costs.shape)
        if not np.isfinite(costs[c, d]):
            return None
        out[p] = (int(c), int(d))
        available[d] = False
    return out


class JobByJob(Planner):
    """Job by job on the ranks of the point values at B' among all the portfolio's configurations (`rank_costs`, then the layout's
    mask, as run). Order: more couplings first (`couplings`; the run took m from MQLib's info file, zero-weight edges included:
    DEPARTURES A1), or without couplings the seeded hash order (`instance_order`). Each job one call, the longest that fits B'
    (at most its own profile's end under `own_length_cap`, as run: F1). Planned: the largest point value of the chosen pairs."""

    def __init__(self, couplings: Mapping[str, int] | None = None, own_end: OwnEnd | None = None, own_length_cap: bool = True,
                 seed: int = SEED) -> None:
        self.couplings, self.own_end, self.own_length_cap, self.seed = couplings, own_end, own_length_cap, seed
        self.name = "indep" if couplings is None else "indep_size"

    def plan(self, batch: Batch, prediction: Prediction) -> Planned:
        values = point_values(batch, prediction)
        order = instance_order(batch.jobs, self.seed) if self.couplings is None else size_order(batch.jobs, self.couplings)
        assignment = independent_first_available(masked(batch, rank_costs(values)), order)
        if assignment is None:
            raise ValueError("job by job: a job has no admissible device left (the run gave no plan)")
        plan = one_call_plan(batch, assignment, [batch.planning_ms] * len(batch.jobs), self.own_end, self.own_length_cap)
        chosen = {job: float(values[j, c]) for j, (job, (c, _)) in enumerate(zip(batch.jobs, assignment))}
        return Planned(plan_of(plan), max(chosen.values()), chosen)
