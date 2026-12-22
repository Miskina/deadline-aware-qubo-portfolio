"""Weighting of batch losses (inventory §0 LW, CLIP, POOL; the paper's sim_numbers.py and results_figures.py).

Inputs are Series indexed by (layout, deadline_ms, batch) (tables.wide), one value per observation of one policy or one paired
difference (comparator minus policy, pp). The paper's main analysis clips losses at zero first (`clip`); signed regret, selection,
live and larger-batch statistics do not, so clipping is never applied here implicitly.

LW    the mean over the batches of each (layout, deadline), then the plain mean over the layouts: every layout weighs the same,
      every batch 1 / (L n_layout) within its deadline. Computed as the paper did (pandas group means), so the same floats.
POOL  quantiles over the batches of all layouts pooled, linear interpolation (pandas default)."""
from __future__ import annotations

from typing import TypeVar, cast

import numpy as np
import pandas as pd

LEVELS = ("layout", "deadline_ms")
Frame = TypeVar("Frame", pd.Series, pd.DataFrame)


def clip(x: Frame) -> Frame:
    """Losses below zero (rounding below the best known value) set to zero: the paper's reporting rule."""
    return x.clip(lower=0)


def layout_mean(x: Frame) -> Frame:
    """LW mean per deadline."""
    return cast(Frame, x.groupby(list(LEVELS)).mean().groupby("deadline_ms").mean())


def cell_means(x: Frame) -> Frame:
    """Mean per (layout, deadline) cell."""
    return cast(Frame, x.groupby(list(LEVELS)).mean())


def weights(x: pd.Series) -> pd.Series:
    """1 / (L n_layout) per observation within its deadline: the LW mean is the weighted sum."""
    n = pd.Series(x.groupby(list(LEVELS)).transform("size"), index=x.index, dtype=float)
    L = pd.Series(x.groupby("deadline_ms").transform(lambda s: s.index.get_level_values("layout").nunique()), index=x.index, dtype=float)
    return cast(pd.Series, 1 / (L * n))


def moments(x: pd.Series) -> pd.DataFrame:
    """Per deadline the LW mean, second moment, variance (second moment minus the squared mean) and standard deviation."""
    m1, m2 = layout_mean(x), layout_mean(x ** 2)
    var = m2 - m1 ** 2
    return pd.DataFrame({"mean": m1, "second": m2, "variance": var, "sd": np.sqrt(var.clip(lower=0))})


def pooled_quantile(x: Frame, q: float) -> Frame:
    """POOL quantile per deadline (linear interpolation)."""
    return cast(Frame, x.groupby("deadline_ms").quantile(q))


def share_above(x: Frame, threshold: float) -> Frame:
    """LW share (0..1) of observations strictly above the threshold."""
    return layout_mean((x > threshold).astype(float))


def pooled_share_above(x: pd.Series, threshold: float) -> pd.Series:
    """Pooled share (0..1) of observations strictly above the threshold."""
    return (x > threshold).groupby("deadline_ms").mean()


def worst_share(x: pd.Series, fraction: float = .01) -> pd.Series:
    """Per deadline the share of the pooled sum held by the round(fraction n) largest observations."""
    def one(v: pd.Series) -> float:
        s = np.sort(v.to_numpy())[::-1]
        return float(s[:round(fraction * len(s))].sum() / s.sum())
    return x.groupby("deadline_ms").apply(one)


def tail_curve(delta: pd.Series, floor: float = .001) -> tuple[np.ndarray, np.ndarray]:
    """Figure 9 for one deadline: thresholds t (the floor, then every observed change above it) and the LW share in % of
    observations whose change exceeds t strictly, right-continuous (a change equal to a threshold is not counted there)."""
    w = weights(delta)
    above = delta > floor
    mass = w.loc[above].groupby(delta.loc[above]).sum().sort_index()
    x = np.r_[floor, mass.index.to_numpy()]
    y = np.r_[100 * mass.iloc[::-1].cumsum().to_numpy()[::-1], 0.]
    return x, y


def relative_reduction(policy: pd.Series, comparator: pd.Series) -> pd.Series:
    """1 - policy / comparator of LW means; undefined (NaN) where the comparator's mean is zero."""
    return cast(pd.Series, 1 - policy / comparator.where(comparator != 0))


def cells_lower(policy: pd.Series, comparator: pd.Series) -> int:
    """Number of (layout, deadline) cells where the policy's mean is strictly below the comparator's."""
    return int((cell_means(policy) < cell_means(comparator)).sum())
