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
from functools import cache
from pathlib import Path

import numpy as np

from .data import instances, layout, profiles

DATA = Path(__file__).resolve().parents[2] / "data"
BELOW = 1e-6
ALGORITHMS = layout.ALGORITHMS


@cache
def _table(pool, data=DATA):
    with open(data / layout.path("bounds", pool), newline="") as f:
        return {r["instance"]: (float(r["L_Q"]), float(r["C_Q"])) for r in csv.DictReader(f)}


def bound(pool, instance):
    """(L_Q, C_Q) of an instance."""
    return _table(pool)[instance]


def gap(E, L_Q, C_Q):
    """(E - L_Q) / C_Q elementwise; 0 for an energy below L_Q by rounding only, and everywhere when C_Q = 0."""
    E = np.asarray(E, np.float64)
    if C_Q == 0:
        return np.zeros_like(E)
    g = (E - L_Q) / C_Q
    return np.where((g < 0) & (E >= L_Q - BELOW * abs(L_Q)), 0.0, g)


def zero_value(pool, instance):
    """v_j: the gap of the all-zero assignment (energy 0), what a job without draws reports (App. B)."""
    return float(gap(np.array([0.0]), *bound(pool, instance))[0])


def random_value(pool, instance):
    """g_rand: the gap of E_rand = sum_i q_i / 2 + sum_{i<j} w_ij / 4, the mean energy of a uniformly random assignment."""
    q, _, _, w = instances.coefficients(pool, instance)
    L_Q, C_Q = bound(pool, instance)
    return (float(q.sum() / 2 + w.sum() / 4) - L_Q) / C_Q


def best_value(pool, instance, algorithms=ALGORITHMS):
    """g*: the lowest gap of any stored run of the algorithms on the instance, at any count, start states included."""
    lowest = min(float(profiles.load(pool, a, instance, lowest=1).runs.min()) for a in algorithms)
    return float(gap(np.array([lowest]), *bound(pool, instance))[0])


def loss(g, best, random):
    """The reported loss in %: 100 (g - g*) / (g_rand - g*)."""
    return 100 * (np.asarray(g, np.float64) - best) / (random - best)


def batch_loss(job_losses):
    """A batch loses what its worst job loses."""
    return float(np.max(job_losses))
