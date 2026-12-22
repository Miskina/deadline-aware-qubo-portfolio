"""One possible profile per job, the average of its neighbours' (paper, App. C "Planning objective and number of calls"; design note 24):
planning without the uncertainty about which neighbour a job behaves like.

The i-th lowest draw of a call is the weighted mean of the neighbours' i-th lowest; the best single call is the smallest weighted
mean of their 11th-lowest gaps (energy first, at the union of their knots), as water-filling's reference."""
from __future__ import annotations

import numpy as np

from ...scheduling.local_search import JobState, job_state
from ...scheduling.problem import Batch, PossibleProfiles
from ...scheduling.waterfill import ReferenceRule, all_pairs
from .prediction import NeighbourProfiles


class AverageProfile(PossibleProfiles):
    def __init__(self, neighbours: NeighbourProfiles) -> None:
        self.neighbours, self.weights = neighbours, np.array([1.0])

    def end(self, configuration: str) -> int:
        return self.neighbours.end(configuration)

    def lowest(self, configuration: str, Ns: np.ndarray) -> np.ndarray:
        return average(self.neighbours.weights, self.neighbours.lowest(configuration, Ns))

    def best_single(self, configuration: str, n: int) -> np.ndarray:
        x = self.neighbours
        s = x.profile_set[configuration]
        at = np.unique(np.r_[np.concatenate([x.training.knots(s, j) for j in x.rows]), int(n)])
        at = at[at <= n]
        return (x.weights[None] @ np.stack([x.training.value(s, j, at) for j in x.rows])).min(1)


def average(weights: np.ndarray, draws: np.ndarray) -> np.ndarray:
    """(1, ...): the weighted mean over the first axis."""
    return np.tensordot(weights, draws, 1)[None]


def average_state(batch: Batch, j: int, profiles: PossibleProfiles, reference: ReferenceRule = all_pairs) -> JobState:
    """Job j on its average profile, with the candidate calls of its neighbours: a call one neighbour needs stays a candidate even
    if a shorter one is as good on average (as run)."""
    if not isinstance(profiles, NeighbourProfiles):
        raise TypeError("the average profile is made from a job's neighbours")
    x = job_state(batch, j, profiles, reference)
    return JobState(x.calls, x.t, x.device, average(x.weights, x.draws), np.array([1.0]),
                    job_state(batch, j, AverageProfile(profiles), reference).reference, x.zero_value)
