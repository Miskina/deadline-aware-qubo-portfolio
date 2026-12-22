"""The training profiles a prediction averages: each training instance's 11 lowest runs at its measured counts (data/profiles.py's
reading rule), as energies and as gaps, and per profile set the training curves' changes of intercept and slope in log N.

Kept for speed and for bit-for-bit equality with the run: the weighted mean of the training curves at the union of the
neighbours' knots is computed by running sums of each training curve's changes of intercept and slope in log N (`SlopeChanges`),
as the run did; it equals reading every neighbour at every knot up to rounding.
"""
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import numpy.typing as npt

from ... import gap
from ...data import datasets, layout, profiles
from ...scheduling.problem import RANK

NEAR_ZERO = 1e-12     # a knot pair with a value at most this is searched for the steps onto and off the gap floor 0


def _training_item(item: tuple[str, str, tuple[str, ...]]) -> tuple[str, dict[str, profiles.Profile]]:
    pool, name, sets = item
    return name, {s: profiles.load(pool, s, name, lowest=RANK) for s in sets}


class TrainingProfiles:
    """The 11 lowest runs of every training profile, as energies and as gaps, and per profile set the slope changes of the
    11th-lowest gap curves (computed once per set, on first use). energy: {profile set: [Profile, one per training instance]}
    (rows sorted, the 11 lowest runs); bounds: [(L_Q, C_Q)] per training instance."""

    def __init__(self, train: Sequence[str], energy: Mapping[str, list[profiles.Profile]],
                 bounds: Sequence[tuple[float, float]]) -> None:
        self.train, self.energy, self.bounds = list(train), dict(energy), list(bounds)
        self.gaps = {s: [p.map(lambda E, b=b: gap.gap(E, *b)) for p, b in zip(ps, self.bounds)] for s, ps in self.energy.items()}
        self._knots: dict[tuple[str, int], np.ndarray] = {}
        self._slopes: dict[str, SlopeChanges] = {}

    @classmethod
    def load(cls, train: Sequence[str], sets: Sequence[str] = layout.ALGORITHMS, workers: int = 8) -> "TrainingProfiles":
        """The stored profiles of the training instances (data/profiles.py), read in `workers` processes."""
        master = datasets.instances()
        items = [(master[x]["pool"], x, tuple(sets)) for x in train]
        with ProcessPoolExecutor(workers) as ex:
            got = dict(ex.map(_training_item, items, chunksize=16))
        return cls(train, {s: [got[x][s] for x in train] for s in sets}, [gap.bound(master[x]["pool"], x) for x in train])

    def value(self, s: str, j: int, N: npt.ArrayLike) -> np.ndarray:
        """Training profile j of set s at the counts N: the 11th-lowest energy read at N, then its gap (energy first)."""
        p = self.energy[s][j]
        e = profiles.at(profiles.Profile(p.grid, p.runs[:, RANK - 1:RANK]), N)[..., 0]
        return gap.gap(e, *self.bounds[j])

    def lowest(self, s: str, j: int, N: npt.ArrayLike) -> np.ndarray:
        """Training profile j of set s at the counts N: its 11 lowest gaps (gap first), shape N.shape + (11,)."""
        return profiles.at(self.gaps[s][j], N)

    def end(self, s: str, j: int) -> int:
        return self.energy[s][j].end

    def knots(self, s: str, j: int) -> np.ndarray:
        """The counts between which training curve j is linear in log N (so a weighted sum of curves takes its smallest value over
        N <= n at a knot or at n): 0, the measured counts >= 1, and either side of each step onto or off the gap floor 0."""
        if (s, j) not in self._knots:
            g = self.energy[s][j].grid[1:]
            v = self.value(s, j, g)
            out = [np.r_[0, g]]
            for a in np.flatnonzero(np.minimum(v[:-1], v[1:]) <= NEAR_ZERO):
                n = np.arange(g[a], g[a + 1] + 1)
                d = self.value(s, j, n)
                z = np.flatnonzero((d[1:] == 0) != (d[:-1] == 0))
                out += [n[z], n[z] + 1]
            self._knots[(s, j)] = np.unique(np.concatenate(out)).astype(np.int64)
        return self._knots[(s, j)]

    def slopes(self, s: str) -> "SlopeChanges":
        if s not in self._slopes:
            self._slopes[s] = SlopeChanges(self, s)
        return self._slopes[s]


class SlopeChanges:
    """Every training curve of a set as straight pieces in log N between its own knots, kept as the changes of intercept (A) and
    slope (B) at each knot, indexed by the knot's place among the set's distinct knots G; V0 the values at N = 0."""

    def __init__(self, training: TrainingProfiles, s: str) -> None:
        knots = [training.knots(s, j) for j in range(len(training.train))]
        self.G = np.unique(np.concatenate(knots)).astype(np.int64)
        self.cnt = np.array([len(k) for k in knots], np.int64)
        self.off = np.r_[0, np.cumsum(self.cnt)]
        self.A, self.B, self.V0 = np.zeros(self.off[-1]), np.zeros(self.off[-1]), np.zeros(len(knots))
        for j, k in enumerate(knots):
            v = training.value(s, j, k)
            x, y = np.log(k[1:].astype(np.float64)), v[1:]
            b = np.r_[np.diff(y) / np.diff(x), 0.0]   # flat beyond the last knot
            self.V0[j] = v[0]
            a, e = self.off[j] + 1, self.off[j + 1]
            self.A[a:e], self.B[a:e] = np.diff(np.r_[0.0, y - b * x]), np.diff(np.r_[0.0, b])
        self.logG = np.r_[0.0, np.log(self.G[1:].astype(np.float64))]
        self.id = np.searchsorted(self.G, np.concatenate(knots))

    def average(self, w: np.ndarray, j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(knots U, values V): sum_x w[x] curve j[x] at the union of their knots, by running sums of the changes."""
        c = self.cnt[j]
        i = np.repeat(self.off[j] - np.r_[0, np.cumsum(c)[:-1]], c) + np.arange(c.sum())
        at, ww, n = self.id[i], np.repeat(w, c), len(self.G)
        V = np.cumsum(np.bincount(at, ww * self.A[i], n)) + np.cumsum(np.bincount(at, ww * self.B[i], n)) * self.logG
        V[0] = w @ self.V0[j]
        u = np.flatnonzero(np.bincount(at, minlength=n))
        return self.G[u], V[u]
