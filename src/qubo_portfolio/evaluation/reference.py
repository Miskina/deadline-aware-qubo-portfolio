"""The reachable best: the best true value one call can read within the full deadline at the measured times (design note 20, §1).

The regret of a job after execution is taken against it (the run's `reference`); per algorithm it gives the single-call winners of
Figure 11. It is neither g* of the reported loss (gap.best_value) nor the predicted reference of the planners.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from .. import gap
from ..data import profiles
from ..scheduling.problem import RANK

FIT_TOL = 1e-9      # ms: a set-up fits the deadline up to this
WIN_TOL = 0.01      # percentage points: an algorithm within this of the lowest loss wins too
SEVERAL, ALL = "2-3 tied", "all four tied"


def running_minimum(profile: profiles.Profile, L_Q: float, C_Q: float, upto: int) -> np.ndarray:
    """The best RANK-th lowest gap at any count <= n, for n = 0 ... min(upto, end). Read at every count, not only the measured ones:
    the interpolation between equal rows can fall one rounding below them (the run's values contain it)."""
    kth = profiles.Profile(profile.grid, profile.runs[:, RANK - 1:RANK])
    E = profiles.at(kth, np.arange(min(upto, profile.end) + 1))[:, 0]
    return np.minimum.accumulate(gap.gap(E, L_Q, C_Q))


def reachable_values(by_set: Mapping[str, profiles.Profile], sets: Sequence[str], bound: tuple[float, float], F: np.ndarray, s: np.ndarray,
                     deadlines: Sequence[float]) -> np.ndarray:
    """(deadlines, configurations): the best value of one call of an instance within each deadline, inf where the set-up does not
    fit. sets: each configuration's profile set; F, s (configurations,): the measured times in ms."""
    B = np.asarray(deadlines, np.float64)[:, None]
    N = np.floor(np.maximum((B - F) / s, 0.0))
    out = np.full(N.shape, np.inf)
    for name in dict.fromkeys(sets):
        c = np.flatnonzero([x == name for x in sets])
        n = np.minimum(N[:, c], by_set[name].end).astype(np.int64)
        out[:, c] = running_minimum(by_set[name], *bound, int(n.max()))[n]
    return np.where(F <= B + FIT_TOL, out, np.inf)


def reachable_best(values: np.ndarray, admissible: np.ndarray, zero_value: float) -> np.ndarray:
    """(deadlines,): the best of `reachable_values` over the admissible configurations; the zero assignment's value where none fits."""
    best = values[:, admissible].min(axis=1, initial=np.inf)
    return np.where(np.isfinite(best), best, zero_value)


def best_by_algorithm(values: np.ndarray, algorithms: Sequence[str]) -> dict[str, np.ndarray]:
    """{algorithm: (deadlines,) its best value over its configurations}, algorithms in their first order."""
    return {a: values[:, [x == a for x in algorithms]].min(axis=1) for a in dict.fromkeys(algorithms)}


def winner(losses: Mapping[str, float]) -> str:
    """The algorithm whose loss alone is within WIN_TOL of the lowest; SEVERAL or ALL if more are."""
    top = min(losses.values()) + WIN_TOL
    won = [a for a, x in losses.items() if x <= top]
    return won[0] if len(won) == 1 else ALL if len(won) == len(losses) else SEVERAL
