"""What the planners read (design note 4; paper, Sec. 4.2): a predicted profile at any N is the weighted average of the training
profiles read at N. The planners take two views of it (`ProfilePrediction`):
  predicted values        (water-filling) q-hat per job and configuration: the weighted mean of the training profiles'
                          11th-lowest gap, with every neighbour of nonzero weight; exact at the union of the neighbours' knots,
                          linear in log N between them, rounded to 10 decimals (`WeightedMeanValue`). Read energy first: the
                          11th-lowest energy at N, then its gap.
  possible profiles       (local search) the neighbours themselves, top 15 of the forest (all 7 of the kNN), weights renormalised;
                          each neighbour's 11 lowest gaps at any N, read gap first (the gap of the sorted runs, then at N), and
                          its best single call up to n (`NeighbourProfiles`).
The two orders of reading differ in the last bits; both are what the run used (docs/PAPER_VS_CODE.md R1).
"""
from collections.abc import Mapping, Sequence

import numpy as np
import numpy.typing as npt

from ...scheduling.problem import PossibleProfiles, PredictedValue, Prediction
from .training_profiles import TrainingProfiles

DECIMALS = 10         # predicted values are rounded to this, so that equal values are ties


def log_steps(n: int) -> np.ndarray:
    """log N for N = 0 (as 0), 1, ..., n."""
    return np.r_[0.0, np.log(np.arange(1, n + 1, dtype=np.float64))]


class WeightedMeanValue(PredictedValue):
    """q-hat of one job and configuration: the weighted mean over the neighbours of each one's value of one call (paper: the
    'mean values' of Algorithm 2); kept at the union of the neighbours' knots, straight in log N between them, flat after `end`.
    Knots U (U[0] = 0, U[1] = 1) and values V rounded to DECIMALS; values in between are rounded again."""

    def __init__(self, U: npt.ArrayLike, V: npt.ArrayLike) -> None:
        self.U, self.V = np.asarray(U, np.int64), np.round(np.asarray(V, np.float64), DECIMALS)
        self.end = int(self.U[-1])
        self._L: np.ndarray | None = None

    def _log(self) -> np.ndarray:
        if self._L is None:
            self._L = log_steps(self.end)
        return self._L

    def at(self, N: npt.ArrayLike) -> np.ndarray:
        """Values at the counts N >= 1."""
        U, V = self.U, self.V
        N = np.minimum(np.asarray(N, np.int64), U[-1])
        k = np.searchsorted(U, N, side="right") - 1
        k2 = np.minimum(k + 1, len(U) - 1)
        L = self._log()
        span = L[U[k2]] - L[U[k]]
        t = np.where(span > 0, (L[N] - L[U[k]]) / np.where(span > 0, span, 1.0), 0.0)
        return np.round(V[k] + t * (V[k2] - V[k]), DECIMALS)

    def values(self, upto: int) -> np.ndarray:
        """The values at N = 0 .. min(upto, end)."""
        U, V = self.U, self.V
        n = min(int(upto), self.end)
        if n < 1:
            return V[:1].copy()
        m = int(np.searchsorted(U, n, side="right"))
        a, b = U[1:m], np.minimum(np.r_[U[2:m], n + 1], n + 1)
        k2 = np.minimum(np.arange(1, m) + 1, len(U) - 1)
        L = self._log()
        span = L[U[k2]] - L[a]
        slope = np.where(span > 0, (V[k2] - V[1:m]) / np.where(span > 0, span, 1.0), 0.0)
        c = b - a
        return np.round(np.r_[V[0], np.repeat(V[1:m], c) + np.repeat(slope, c) * (L[1:n + 1] - np.repeat(L[a], c))], DECIMALS)

    def best(self, upto: int) -> tuple[float, int]:
        """(the smallest value over N <= upto, the largest N attaining it)."""
        U, V = self.U, self.V
        n = int(upto)
        m = max(int(np.searchsorted(U, n, side="right")), 1)
        v = V[:m]
        i = m - 1 - int(np.argmin(v[::-1]))
        best, N = float(v[i]), int(U[i])
        if n > U[m - 1]:
            x = float(self.at([n])[0]) if n >= 1 else float(V[0])
            if x <= best:
                best, N = x, n
        return best, N


class NeighbourProfiles(PossibleProfiles):
    """The possible profiles of one job: training profiles `rows` with their weights (summing to 1)."""

    def __init__(self, training: TrainingProfiles, rows: npt.ArrayLike, weights: npt.ArrayLike,
                 profile_set: Mapping[str, str]) -> None:
        self.training, self.rows, self.weights, self.profile_set = training, np.asarray(rows), np.asarray(weights, float), profile_set

    def end(self, configuration: str) -> int:
        """The last measured count of the longest of these profiles."""
        s = self.profile_set[configuration]
        return max(self.training.end(s, j) for j in self.rows)

    def lowest(self, configuration: str, Ns: np.ndarray) -> np.ndarray:
        """(profiles, len(Ns), 11): each profile's 11 lowest gaps at the counts Ns (gap first)."""
        s = self.profile_set[configuration]
        Ns = np.asarray(Ns)
        return np.stack([self.training.lowest(s, j, Ns) for j in self.rows])

    def best_single(self, configuration: str, n: int) -> np.ndarray:
        """(profiles,): each profile's smallest 11th-lowest gap (energy first) over N <= n, read at the union of these profiles'
        knots up to n and at n."""
        s = self.profile_set[configuration]
        pts = np.unique(np.r_[np.concatenate([self.training.knots(s, j) for j in self.rows]), int(n)])
        pts = pts[pts <= n]
        M = np.stack([self.training.value(s, j, pts) for j in self.rows])
        return (np.eye(len(self.rows)) @ M).min(1)


class ProfilePrediction(Prediction):
    """The Prediction of design note 4 for a set of query instances: predicted values from the weights W_values (every
    neighbour), possible profiles from W_profiles (capped, renormalised again per job)."""

    def __init__(self, training: TrainingProfiles, names: Sequence[str], W_values: np.ndarray, W_profiles: np.ndarray,
                 profile_set: Mapping[str, str]) -> None:
        self.training, self.names, self.row = training, list(names), {x: i for i, x in enumerate(names)}
        self.W_values, self.W_profiles, self.profile_set = W_values, W_profiles, profile_set
        self._values: dict[tuple[str, str], WeightedMeanValue] = {}

    def value_of_set(self, job: str, profile_set: str) -> WeightedMeanValue:
        """q-hat of a job on the configurations that read `profile_set` (computed once per job and set)."""
        key = (job, profile_set)
        if key not in self._values:
            w = self.W_values[self.row[job]]
            j = np.flatnonzero(w)
            self._values[key] = WeightedMeanValue(*self.training.slopes(profile_set).average(w[j], j))
        return self._values[key]

    def value(self, job: str, configuration: str) -> WeightedMeanValue:
        return self.value_of_set(job, self.profile_set[configuration])

    def possible_profiles(self, job: str) -> NeighbourProfiles:
        w = self.W_profiles[self.row[job]]
        rows = np.flatnonzero(w > 0)
        return NeighbourProfiles(self.training, rows, w[rows] / w[rows].sum(), self.profile_set)
