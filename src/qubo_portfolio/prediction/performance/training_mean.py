"""The training mean as a prediction (the stored files call it best_single): every job is predicted by the mean of the training
profiles, the same for every job.

  UniformValue / uniform_values   water-filling's q-hat (the run's `pipeline.uniform_curve`): the mean of the training curves at
                                  the union of their knots, interpolated to every N (linear in log N) and rounded once
  MeanProfile / mean_profile      the local search's one possible profile (the run's `baselines_20261216.add_mean`): one more
                                  training instance, the mean of the training profiles' 11 lowest gaps on a ratio-1.02 grid
  TrainingMeanPrediction          both views as a `Prediction`; `training_mean` builds it
  local_search_charge             D-hat of the training mean under the local search, without features (the run's `meanD`)

Both views are the run's own paths, so that the stored plans are reproduced bit for bit (design note 15; DEPARTURES G4).
"""
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import numpy.typing as npt

from ...data import profiles
from ...data.tables import read_exact
from ...scheduling.problem import RANK, PossibleProfiles, PredictedValue, Prediction
from .prediction import DECIMALS
from .training_profiles import NEAR_ZERO, TrainingProfiles

CHUNK = 4096         # counts per matrix-vector product of the knot values (the run's curve_grid.weighted)
RATIO = 1.02         # the pseudo-neighbour's grid: the longest end divided by powers of 1.02
TAIL_CHUNK = 64      # counts per mean of the training tails (the run's add_mean)


class UniformValue(PredictedValue):
    """q-hat of the training mean on one profile set, for every job: values D at every N = 0 .. end (rounded to DECIMALS), flat
    beyond; the knots U at which the best value up to n is read."""

    def __init__(self, D: npt.ArrayLike, U: npt.ArrayLike) -> None:
        self.D, self.U = np.asarray(D, np.float64), np.asarray(U, np.int64)
        self.end = len(self.D) - 1

    def values(self, upto: int) -> np.ndarray:
        return self.D[:min(int(upto), self.end) + 1].copy()

    def best(self, upto: int) -> tuple[float, int]:
        """(the smallest value over the knots <= upto and upto itself, the largest of those N attaining it), as the run read it."""
        n = int(upto)
        pts = np.unique(np.r_[self.U[self.U <= n], n])
        V = self.D[np.minimum(pts, self.end)]
        i = len(V) - 1 - int(np.argmin(V[::-1]))
        return float(V[i]), int(pts[i])


def union_knots(training: TrainingProfiles, s: str) -> np.ndarray:
    """The union of every training curve's knots on profile set s."""
    return np.unique(np.concatenate([training.knots(s, j) for j in range(len(training.train))]))


def knot_values(training: TrainingProfiles, s: str, U: np.ndarray, chunk: int = CHUNK) -> np.ndarray:
    """The uniform mean of the training curves (energy first) at the counts U: w @ (curves x counts), w = 1 / (training
    instances), in column chunks of `chunk` counts."""
    J = len(training.train)
    w = np.full(J, 1.0 / J)
    M = np.stack([training.value(s, j, U) for j in range(J)])
    parts = [w @ np.ascontiguousarray(M[:, a:a + chunk]) for a in range(0, len(U), chunk)]
    return np.concatenate(parts) if parts else np.zeros(0)


def uniform_values(training: TrainingProfiles, s: str, chunk: int = CHUNK) -> UniformValue:
    """The run's uniform_curve: the mean at the union U of the training knots, then every N = 0 .. U[-1] linear in log N between
    them ((1 - t) a + t b), rounded once to DECIMALS."""
    U = union_knots(training, s)
    V = knot_values(training, s, U, chunk)
    dense = profiles.at(profiles.Profile(U, V[:, None]), np.arange(int(U[-1]) + 1))[:, 0]
    return UniformValue(np.round(dense, DECIMALS), U)


def mean_grid(end: int, ratio: float = RATIO) -> np.ndarray:
    """1, round(end / ratio^k) for k = 0 .. floor(log end / log ratio), and end; ascending, unique."""
    k = np.arange(int(np.log(end) / np.log(ratio)) + 1)
    N = np.unique(np.r_[1, np.round(end / ratio ** k), end].astype(np.int64))
    return N[N >= 1]


def mean_tails(training: TrainingProfiles, s: str, ratio: float = RATIO, chunk: int = TAIL_CHUNK) -> profiles.Profile:
    """The pseudo-neighbour's profile on set s: at the counts of `mean_grid` (of the longest training end) the mean over the
    training profiles of their 11 lowest gaps read at N (gap first), in chunks of `chunk` counts; at N = 0 the mean of their
    start rows."""
    J = range(len(training.train))
    end = max(training.end(s, j) for j in J)
    N = mean_grid(end, ratio)
    T = np.stack([training.lowest(s, j, N) for j in J])
    G = np.concatenate([np.ascontiguousarray(T[:, a:a + chunk]).mean(0) for a in range(0, len(N), chunk)])
    G0 = np.stack([training.gaps[s][j].runs[0] for j in J]).mean(0)
    return profiles.Profile(np.r_[0, N].astype(np.int64), np.vstack([G0[None], G]))


def curve_knots(curve: profiles.Profile) -> np.ndarray:
    """The knots of a one-column curve: 0, its counts, and either side of each step onto or off the gap floor 0."""
    g = curve.grid[1:]
    v = profiles.at(curve, g)[:, 0]
    out = [np.r_[0, g]]
    for a in np.flatnonzero(np.minimum(v[:-1], v[1:]) <= NEAR_ZERO):
        n = np.arange(g[a], g[a + 1] + 1)
        d = profiles.at(curve, n)[:, 0]
        z = np.flatnonzero((d[1:] == 0) != (d[:-1] == 0))
        out += [n[z], n[z] + 1]
    return np.unique(np.concatenate(out)).astype(np.int64)


class MeanProfile(PossibleProfiles):
    """The training mean as the one possible profile of a job (weight 1): per profile set its 11 lowest gaps on its own grid
    (`mean_tails`), read linearly in log N, flat beyond the end; its value of one call is the 11th of them."""

    def __init__(self, tails: Mapping[str, profiles.Profile], profile_set: Mapping[str, str]) -> None:
        self.tails, self.profile_set = dict(tails), profile_set
        self.weights = np.array([1.0])
        self.curves = {s: profiles.Profile(p.grid, p.runs[:, RANK - 1:RANK]) for s, p in self.tails.items()}
        self._knots = {s: curve_knots(c) for s, c in self.curves.items()}

    def end(self, configuration: str) -> int:
        return self.tails[self.profile_set[configuration]].end

    def lowest(self, configuration: str, Ns: np.ndarray) -> np.ndarray:
        """(1, len(Ns), 11)."""
        return profiles.at(self.tails[self.profile_set[configuration]], np.asarray(Ns))[None]

    def best_single(self, configuration: str, n: int) -> np.ndarray:
        """(1,): the smallest 11th-lowest gap over the knots <= n and n."""
        s = self.profile_set[configuration]
        pts = np.unique(np.r_[self._knots[s], int(n)])
        pts = pts[pts <= n]
        return profiles.at(self.curves[s], pts)[:, 0].min(keepdims=True)


class TrainingMeanPrediction(Prediction):
    """The training mean for any job: water-filling's values per profile set, the local search's one possible profile."""

    def __init__(self, values: Mapping[str, UniformValue], mean: MeanProfile, profile_set: Mapping[str, str]) -> None:
        self.values, self.mean, self.profile_set = dict(values), mean, profile_set

    def value(self, job: str, configuration: str) -> UniformValue:
        return self.values[self.profile_set[configuration]]

    def possible_profiles(self, job: str) -> MeanProfile:
        return self.mean


def training_mean(training: TrainingProfiles, profile_set: Mapping[str, str]) -> TrainingMeanPrediction:
    """The training mean's prediction for the profile sets the configurations read."""
    sets = sorted(set(profile_set.values()))
    return TrainingMeanPrediction({s: uniform_values(training, s) for s in sets},
                                  MeanProfile({s: mean_tails(training, s) for s in sets}, profile_set), profile_set)


def local_search_charge(run: Path | str) -> dict[str, float]:
    """Per layout D-hat of the training mean under the local search, without the features: the training mean's timing and
    prediction under water-filling (best_single x minmax_wf: timing_ms + predictor_ms) and the kNN's planning under the local
    search (knn_euclid x cp_Et: assemble_ms + solve_ms), summed in that order (overhead_plan.csv of the run)."""
    op = read_exact(Path(run) / "overhead_plan.csv").set_index(["layout", "model", "policy"])
    out = {}
    for layout in sorted(set(op.index.get_level_values(0))):
        w, c = op.loc[(layout, "best_single", "minmax_wf")], op.loc[(layout, "knn_euclid", "cp_Et")]
        out[str(layout)] = float(w.timing_ms + w.predictor_ms + c.assemble_ms + c.solve_ms)
    return out
