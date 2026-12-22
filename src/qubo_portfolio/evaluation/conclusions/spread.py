"""Is the spread, or the tail, of our batch losses smaller than another policy's (design note 28): the difference of the standard deviations
or of the 99th percentiles, with groups of batches resampled and the whole statistic recomputed in every draw."""
from __future__ import annotations

from collections.abc import Callable
from typing import cast

import numpy as np
import pandas as pd

from ..statistics.bootstrap import cluster_statistic, cluster_sums
from .tests import DRAWS, SEEDS, judged, layouts_of

Counts = np.ndarray   # draws x groups: how often each group was drawn
Statistic = Callable[[pd.Series, np.ndarray, Counts], np.ndarray]   # losses of one deadline, group of each batch, counts -> one value per draw


def standard_deviation(x: pd.Series, group: np.ndarray, counts: Counts) -> np.ndarray:
    """Layouts weighted equally, from the first and second moments (as weighting.moments)."""
    names = layouts_of(x)
    first, second = (cluster_statistic(counts, *cluster_sums(y, group, counts.shape[1], names)) for y in (x, x ** 2))
    return np.sqrt(np.clip(second - first ** 2, 0, None))


def percentile_99(x: pd.Series, group: np.ndarray, counts: Counts) -> np.ndarray:
    """Over the batches of all layouts, linear interpolation (as weighting.pooled_quantile)."""
    order = np.argsort(x.to_numpy(), kind="stable")
    v, out = x.to_numpy()[order], []
    for c in np.array_split(counts, max(1, len(counts) // 500)):
        up_to = np.cumsum(c[:, group[order]], axis=1)     # draws x batches: how many batches are at or before each value
        at = .99 * (up_to[:, -1:] - 1)
        low, high = (v[(up_to > k).argmax(axis=1)] for k in (np.floor(at), np.ceil(at)))
        out.append(low + (at - np.floor(at))[:, 0] * (high - low))
    return np.concatenate(out)


def smaller(other: pd.Series, ours: pd.Series, groups: pd.Series, statistic: Statistic) -> pd.DataFrame:
    """Per deadline: statistic(other) - statistic(ours), as `judged`."""
    deadlines, estimates, draws = [], [], [[] for _ in SEEDS]
    for B, x in other.groupby("deadline_ms"):
        x, y = cast(pd.Series, x), cast(pd.Series, ours.loc[x.index])
        names, group = np.unique(groups.reindex(x.index).to_numpy(), return_inverse=True)
        once = np.ones((1, len(names)), int)
        deadlines.append(B)
        estimates.append(float((statistic(x, group, once) - statistic(y, group, once))[0]))
        for s, found in zip(SEEDS, draws):
            counts = np.random.default_rng(s).multinomial(len(names), np.full(len(names), 1 / len(names)), DRAWS)
            found.append(statistic(x, group, counts) - statistic(y, group, counts))
    return judged(estimates, draws, deadlines)
