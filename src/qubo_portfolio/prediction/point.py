"""The point predictions at B' that the one-call baselines compare (design note 16), with the run's arithmetic
(`pipeline.arrival_predict` -> `quantile_neighbourhood.predict`, files predictions/arrival/<model>.csv.gz): per job and
configuration, the value of one call of N = floor(max((B' - F-hat (1 + delta_F)) / (s-hat (1 + delta_s)), 0)) iterations,
sum_x W[job, x] v_x(N) over the training profiles x of nonzero weight (all of them, not the top 15), v_x(N) the 11th-lowest energy
of profile x read at N, then its gap (flat beyond the profile's end). Summed one profile after another in ascending x from 0, as
the run's einsum does; not rounded. This is q-hat (`WeightedMeanValue`) at N up to q-hat's rounding to 10 decimals.
"""
from collections.abc import Iterable

import numpy as np

from ..scheduling.baselines.steps import PointPrediction, planned_n
from ..scheduling.problem import Batch
from .performance import NeighbourProfiles, ProfilePrediction, WeightedMeanValue


class RunPointValues(PointPrediction):
    """A ProfilePrediction with the point values at B'; values kept per (job, profile set, N). `prepare` computes many at once
    (one read of each training profile per profile set), `point_values` computes what is missing for one batch."""

    def __init__(self, prediction: ProfilePrediction) -> None:
        self.prediction = prediction
        self._cache: dict[tuple[str, str, int], float] = {}

    def value(self, job: str, configuration: str) -> WeightedMeanValue:
        return self.prediction.value(job, configuration)

    def possible_profiles(self, job: str) -> NeighbourProfiles:
        return self.prediction.possible_profiles(job)

    def prepare(self, requests: Iterable[tuple[str, str, int]]) -> None:
        """Compute the values of (job, configuration, N) not yet known."""
        p = self.prediction
        by_set: dict[str, set[tuple[str, int]]] = {}
        for job, conf, N in requests:
            s = p.profile_set[conf]
            if (job, s, int(N)) not in self._cache:
                by_set.setdefault(s, set()).add((job, int(N)))
        for s, keys in by_set.items():
            todo = sorted(keys)
            rows = np.array([p.row[job] for job, _ in todo])
            Ns = np.array([N for _, N in todo], np.int64)
            W = p.W_values[rows]
            acc = np.zeros(len(todo))
            for x in np.flatnonzero((W != 0).any(axis=0)):
                acc += W[:, x] * p.training.value(s, int(x), Ns)
            self._cache.update({(job, s, N): float(v) for (job, N), v in zip(todo, acc)})

    def at(self, job: str, configuration: str, N: int) -> float:
        return self._cache[(job, self.prediction.profile_set[configuration], int(N))]

    def requests(self, batch: Batch) -> list[tuple[str, str, int]]:
        """(job, configuration, N) of every job and configuration of the batch, N the longest call that fits B' (no cap)."""
        return [(job, conf, planned_n(batch, j, c, batch.planning_ms)) for j, job in enumerate(batch.jobs)
                for c, conf in enumerate(batch.configurations)]

    def point_values(self, batch: Batch) -> np.ndarray:
        req = self.requests(batch)
        self.prepare(req)
        return np.array([self.at(*r) for r in req]).reshape(len(batch.jobs), len(batch.configurations))
