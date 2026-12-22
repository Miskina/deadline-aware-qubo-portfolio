"""Bootstrap draws of the LW mean of paired differences (inventory §0 FAM, INST, BSH, BWL; design note 14, §3). Plain: any
generator, any number of draws, groups enumerated in sorted order (independent of the order of the rows). Each function returns
the draws (one statistic per replicate) so that an interval (`interval`) and a one-sided p-value (inference.py) come from the
same draws. bootstrap_as_run.py reuses the arithmetic below with the original scripts' enumeration and generator use.

The input `d` is a Series indexed by (layout, deadline_ms, batch) for one deadline: the paired difference of every observation.
Every replicate recomputes the whole statistic: per layout the mean of its resampled observations, then the mean of the layouts
(layouts without a resampled observation are left out, as the paper's nanmean did).

For a drift (variant contrast minus original contrast) pass the difference of the two paired differences with the same groups:
the statistic is linear in d for fixed draws, so the drift's draws are the differences of the two contrasts' draws."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

ROUNDS = 2000


def cluster_statistic(m: np.ndarray, S: np.ndarray, N: np.ndarray) -> np.ndarray:
    """Replicates (rows of m, the draw count of each cluster) of the LW ratio: per layout sum / count of the drawn clusters'
    observations (S, N: clusters x layouts), then the mean over the layouts with any observation."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nanmean(m @ S / (m @ N), axis=1)


def cluster_sums(d: pd.Series, codes: np.ndarray, n_clusters: int, layouts: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """S, N: per (cluster, layout) the sum and the count of d."""
    lay = d.index.get_level_values("layout")
    li = np.array([list(layouts).index(x) for x in lay])
    S, N = np.zeros((n_clusters, len(layouts))), np.zeros((n_clusters, len(layouts)))
    np.add.at(S, (codes, li), d.to_numpy())
    np.add.at(N, (codes, li), 1)
    return S, N


def cluster_draws(d: pd.Series, clusters: pd.Series, layouts: Sequence[str], rng: np.random.Generator,
                  rounds: int = ROUNDS) -> np.ndarray:
    """FAM / INST: clusters (e.g. the family of the worst job) drawn with replacement, as many as there are, by a multinomial;
    clusters enumerated in sorted order."""
    c = clusters.reindex(d.index)
    if c.isna().any():
        raise ValueError("an observation without a cluster")
    names = np.unique(c.to_numpy())
    codes = np.searchsorted(names, c.to_numpy())
    S, N = cluster_sums(d, codes, len(names), layouts)
    m = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), rounds)
    return cluster_statistic(m, S, N)


def membership_weights(families: Sequence[frozenset[str]]) -> tuple[list[str], np.ndarray]:
    """(names, A): A[f, b] = 1 / (number of families of observation b) if f is one of them; names sorted."""
    names = sorted({f for s in families for f in s})
    at = {f: i for i, f in enumerate(names)}
    A = np.zeros((len(names), len(families)))
    for b, s in enumerate(families):
        for f in s:
            A[at[f], b] = 1 / len(s)
    return names, A


def any_family_statistic(m: np.ndarray, A: np.ndarray, d: pd.Series, layouts: Sequence[str]) -> np.ndarray:
    """Replicates of the LW weighted mean where an observation weighs the mean draw count of its families."""
    w = m @ A
    lay = np.asarray(d.index.get_level_values("layout"))
    v = d.to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        per = np.stack([(w[:, lay == x] * v[lay == x]).sum(1) / w[:, lay == x].sum(1) for x in layouts], axis=1)
        return np.nanmean(per, axis=1)


def any_family_draws(d: pd.Series, families: Sequence[frozenset[str]], layouts: Sequence[str], rng: np.random.Generator,
                     rounds: int = ROUNDS) -> np.ndarray:
    """Every family of an observation's jobs counts: families drawn with replacement (multinomial)."""
    names, A = membership_weights(families)
    m = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), rounds)
    return any_family_statistic(m, A, d, layouts)


def shared_batch_draws(d: pd.Series, sizes: dict[str, int], layouts: Sequence[str], rng: np.random.Generator,
                       rounds: int = ROUNDS) -> np.ndarray:
    """BSH: batches resampled; layouts of the same batch size (they hold the same batches) share one draw matrix per (size,
    number of batches), made in the order of `layouts`."""
    tot, made = np.zeros(rounds), {}
    for lay in layouts:
        v = d.xs(lay, level="layout").sort_index().to_numpy()
        key = (sizes[lay], len(v))
        if key not in made:
            made[key] = rng.integers(0, len(v), (rounds, len(v)))
        tot += v[made[key]].mean(1)
    return tot / len(layouts)


def within_layout_draws(differences: Sequence[np.ndarray], rng: np.random.Generator, rounds: int = ROUNDS) -> np.ndarray:
    """BWL: each layout's observations resampled independently (one draw matrix per layout, in the given order), the layout
    means averaged. Narrower than BSH where layouts share batches (code review 04 F3)."""
    return np.asarray(sum(e[rng.integers(0, len(e), (rounds, len(e)))].mean(1) for e in differences) / len(differences))


def interval(draws: np.ndarray, level: float = .95) -> tuple[float, float]:
    """Percentile interval (nanpercentile, linear)."""
    a = 100 * (1 - level) / 2
    lo, hi = np.nanpercentile(draws, [a, 100 - a])
    return float(lo), float(hi)


def by_layout(d: pd.Series, layouts: Sequence[str]) -> list[np.ndarray]:
    """The observations of each layout, by batch, in the order of `layouts`."""
    return [d.xs(lay, level="layout").sort_index().to_numpy() for lay in layouts]
