"""Pairs first, then lengths (paper, App. C.2 `app:modos`; design note 18): a rule fixes each job's (device, configuration), then
water-filling sets the call lengths on those pairs and shares the spare time without changing a job's configuration.

    pairs_by_quality   best pair first: each job its best predicted pair, devices shared (the run's af_quality)
    pairs_by_time      Módos et al. 2016: shortest job first, each to the device that finishes it first at full quality (af_time)

Water-filling chooses the pairs itself, so on the same predictions its value is never above either (Corollary cor:assign-first).
"""
from collections.abc import Sequence

import numpy as np

from ..problem import Batch
from ..waterfill import (OneCallProblem, PairRule, ReferenceRule, Refinement, WaterFilling, all_pairs, lower_each_device,
                         share_as_run)


def full_quality(prob: OneCallProblem, batch: Batch) -> tuple[np.ndarray, np.ndarray]:
    """(jobs, pairs) each: the best predicted value of one call alone on the pair within B', and the planned time of the shortest
    call reaching it; infinity where the planned set-up exceeds B'. An idle job: v_j, in no time."""
    pairs = batch.pairs()
    value, time = np.full((len(batch.jobs), len(pairs)), np.inf), np.full((len(batch.jobs), len(pairs)), np.inf)
    for j in range(len(batch.jobs)):
        for p, (_, c) in enumerate(pairs):
            m = prob.running_min[j][p]
            if not len(m) or batch.setup_ms(j, c) > batch.planning_ms:
                continue
            N = int(np.argmin(m))
            value[j, p] = m[N]
            time[j, p] = 0.0 if N == 0 and prob.idle[j] else batch.setup_ms(j, c) + batch.iteration_ms(j, c) * N
    return value, time


def best_of(value: np.ndarray, time: np.ndarray, among: Sequence[int]) -> int:
    """The pair of `among` with the best value, then the shorter time, then the first."""
    return int(among[int(np.lexsort((time[list(among)], value[list(among)]))[0])])


def pairs_by_quality(prob: OneCallProblem, batch: Batch) -> list[int]:
    """Best pair first: each job its best pair alone, whatever the other jobs take."""
    value, time = full_quality(prob, batch)
    return [best_of(value[j], time[j], range(value.shape[1])) for j in range(len(batch.jobs))]


def pairs_by_time(prob: OneCallProblem, batch: Batch) -> list[int]:
    """Módos et al.'s rule: on each device a job's configuration is its best one there; the jobs, the shortest first (by their
    shortest full-quality time over the devices), each go to the device that would finish them first given the jobs placed."""
    value, time = full_quality(prob, batch)
    K, D = len(batch.jobs), len(batch.devices)
    on = [[p for p, (d, _) in enumerate(batch.pairs()) if d == e] for e in range(D)]
    best = np.array([[best_of(value[j], time[j], on[d]) for d in range(D)] for j in range(K)])
    length = np.take_along_axis(time, best, axis=1)
    load, out = np.zeros(D), [0] * K
    for j in np.argsort(length.min(axis=1), kind="stable"):
        d = int(np.argmin(load + length[j]))
        load[d] += length[j, d]
        out[j] = int(best[j, d])
    return out


class PairsFirst(WaterFilling):
    """Water-filling on the pairs a rule fixed first; the default is best pair first with the run's reference and refinements."""

    name = "pairs_first"

    def __init__(self, pairs: PairRule = pairs_by_quality, reference: ReferenceRule = all_pairs,
                 refine: Sequence[Refinement] = (lower_each_device, share_as_run)) -> None:
        super().__init__(reference, refine, pairs)
