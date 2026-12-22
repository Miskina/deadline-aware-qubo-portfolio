"""The gap, the value of the zero assignment and the reported loss (paper: Sec. 3 "the gap", App. B "What a job reports", Sec. 5
"The reported loss").

The gap of an energy E on instance P is g = (E - L_Q) / C_Q, with L_Q the trivial lower bound (the sum of the negative
coefficients) and C_Q the sum of the absolute coefficients, both read from data/processed/bounds/{mqlib,generated}.csv, the only
bounds of this repository (docs/DATA.md, "Bounds"). An energy below L_Q by rounding only (at most 1e-6 |L_Q|) has gap 0.

The reported loss of a job with gap g is 100 (g - g*) / (g_rand - g*) %: g* the lowest gap of any stored run of any algorithm on
the instance (start states included), g_rand the gap of the mean energy of a uniformly random assignment. A batch loses what its
worst job loses.
"""
import csv
from collections.abc import Sequence
from functools import cache
from pathlib import Path

import numpy as np
import numpy.typing as npt

from . import paths
from .data import layout, profiles

BELOW = 1e-6
ALGORITHMS = layout.ALGORITHMS


@cache
def _table(pool: str, data: Path = paths.DATA) -> dict[str, tuple[float, float]]:
    with open(data / layout.path("bounds", pool), newline="") as f:
        return {r["instance"]: (float(r["L_Q"]), float(r["C_Q"])) for r in csv.DictReader(f)}


def bound(pool: str, instance: str) -> tuple[float, float]:
    """(L_Q, C_Q) of an instance."""
    return _table(pool)[instance]


def gap(E: npt.ArrayLike, L_Q: float, C_Q: float) -> np.ndarray:
    """(E - L_Q) / C_Q elementwise; 0 for an energy below L_Q by rounding only. C_Q = 0 (every coefficient zero) is refused."""
    if not C_Q > 0:
        raise ValueError(f"the gap needs C_Q > 0, got {C_Q}: an instance with every coefficient zero has no gap")
    E = np.asarray(E, np.float64)
    g = (E - L_Q) / C_Q
    return np.where((g < 0) & (E >= L_Q - BELOW * abs(L_Q)), 0.0, g)


def zero_value(pool: str, instance: str) -> float:
    """v_j: the gap of the all-zero assignment (energy 0), what a job without draws reports (App. B)."""
    return float(gap(np.array([0.0]), *bound(pool, instance))[0])


@cache
def _expected_energies(data: Path = paths.DATA) -> dict[tuple[str, str], float]:
    with open(paths.within(data, paths.EXPECTED_ENERGY), newline="") as f:
        return {(r["pool"], r["instance"]): float(r["energy"]) for r in csv.DictReader(f)}


def random_value(pool: str, instance: str) -> float:
    """g_rand: the gap of E_rand = sum_i q_i / 2 + sum_{i<j} w_ij / 4, the mean energy of a uniformly random assignment, as stored
    (verify/expected_energy.py computes the table from the instances and checks it)."""
    return float(gap(np.array([_expected_energies()[pool, instance]]), *bound(pool, instance))[0])


def best_value(pool: str, instance: str, algorithms: Sequence[str] = ALGORITHMS) -> float:
    """g*: the lowest gap of any stored run of the algorithms on the instance, at any count, start states included."""
    lowest = min(float(profiles.load(pool, a, instance, lowest=1).runs.min()) for a in algorithms)
    return float(gap(np.array([lowest]), *bound(pool, instance))[0])


def loss(g: npt.ArrayLike, best: npt.ArrayLike, random: npt.ArrayLike) -> np.ndarray:
    """The reported loss in %: 100 (g - g*) / (g_rand - g*); best and random scalars or one per element of g."""
    b, r = np.asarray(best, np.float64), np.asarray(random, np.float64)
    return 100 * (np.asarray(g, np.float64) - b) / (r - b)


def batch_loss(job_losses: npt.ArrayLike) -> float:
    """A batch loses what its worst job loses."""
    return float(np.max(job_losses))
