"""The two tests behind the conclusions, on paired differences of batch losses (percentage points, positive: ours is better) indexed by
(layout, deadline_ms, batch): is the mean above zero, and does it lie within a margin around zero."""
from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import TypeVar, cast

import numpy as np
import pandas as pd

from ..results.tables import devices
from ..statistics import weighting
from ..statistics.bootstrap import by_layout, cluster_draws, interval, within_layout_draws
from ..statistics.inference import holm, p_one_sided

ALPHA, DRAWS, SEEDS = .05, 20_000, (0, 1, 2)
K = TypeVar("K", bound=Hashable)
Draw = Callable[[pd.Series, np.random.Generator], np.ndarray]   # the differences of one deadline -> bootstrap means


def layouts_of(d: pd.Series) -> list[str]:
    return sorted(set(d.index.get_level_values("layout")))


def by_groups(groups: pd.Series) -> Draw:
    """Resamples groups of batches over all layouts; `groups` has a label for every batch of the differences."""
    return lambda d, rng: cluster_draws(d, groups, layouts_of(d), rng, DRAWS)


def by_batches(d: pd.Series, rng: np.random.Generator) -> np.ndarray:
    """Resamples the batches of each layout on its own."""
    return within_layout_draws(by_layout(d, layouts_of(d)), rng, DRAWS)


def blocks(index: pd.Index, jobs_per_device: int, size: int) -> pd.Series:
    """The block of `size` consecutive jobs each batch is cut from; a layout's batch b holds the jobs k b to k (b + 1) - 1."""
    k = np.array([jobs_per_device * devices(x) for x in index.get_level_values("layout")])
    if (size % k).any():
        raise ValueError(f"batches of {sorted(set(k))} jobs do not fit into blocks of {size}")
    return pd.Series(index.get_level_values("batch").to_numpy() * k // size, index=index)


def _per_deadline(d: pd.Series) -> list[tuple[int, pd.Series]]:
    return [(cast(int, B), cast(pd.Series, x)) for B, x in d.groupby("deadline_ms")]


def judged(estimates: Sequence[float], draws: Sequence[Sequence[np.ndarray]], deadlines: Sequence[int]) -> pd.DataFrame:
    """One row per estimate, Holm over all of them. draws: seed -> estimate -> bootstrap values. mean, 95 % interval (first seed), p: the
    largest adjusted p-value of the seeds that it is above zero, passes: all seeds do; against: all seeds find it below zero;
    p_alone: as p, without the correction; p_below: as p, for below zero."""
    above, below = (np.array([holm([p_one_sided(sign * z) for z in one], ALPHA)[0] for one in draws]).max(axis=0) for sign in (1, -1))
    ends = [interval(z) for z in draws[0]]
    return pd.DataFrame({"mean": estimates, "low": [a for a, _ in ends], "high": [b for _, b in ends], "p": above, "passes": above <= ALPHA,
                         "against": below <= ALPHA, "p_below": below, "p_alone": np.array([[p_one_sided(z) for z in one] for one in draws]).max(axis=0)}, index=pd.Index(deadlines, name="deadline_ms"))


def above_zero_together(differences: Mapping[K, pd.Series], draw: Draw) -> dict[K, pd.DataFrame]:
    """`judged` for each difference and deadline, Holm over all the differences and their deadlines."""
    parts = [(k, B, x) for k, d in differences.items() for B, x in _per_deadline(d)]
    draws = [[draw(x, np.random.default_rng(s)) for _, _, x in parts] for s in SEEDS]
    rows = judged([float(weighting.layout_mean(x).iloc[0]) for _, _, x in parts], draws, [B for _, B, _ in parts])
    of = np.array([list(differences).index(k) for k, _, _ in parts])
    return {k: rows.loc[of == i] for i, k in enumerate(differences)}


def above_zero(d: pd.Series, draw: Draw) -> pd.DataFrame:
    """The same for one difference: Holm over its deadlines."""
    return above_zero_together({"": d}, draw)[""]


def at_least(ours: pd.Series, other: pd.Series, draw: Draw, confidence: float) -> pd.DataFrame:
    """Per deadline: mean(ours) / mean(other), and the value it is above with this confidence (one-sided; the lowest of the seeds)."""
    if not ours.index.equals(other.index):
        raise ValueError("the two are of different batches")
    rows = {}
    for (B, x), (_, y) in zip(_per_deadline(ours), _per_deadline(other), strict=True):
        with np.errstate(divide="ignore", invalid="ignore"):     # a draw where neither has any (0 / 0) is left out
            lowest = [np.nanpercentile(draw(x, np.random.default_rng(s)) / draw(y, np.random.default_rng(s)), 100 * (1 - confidence)) for s in SEEDS]
        rows[B] = {"ratio": float(weighting.layout_mean(x).iloc[0] / weighting.layout_mean(y).iloc[0]), "at_least": float(min(lowest))}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("deadline_ms")


def within_margin(d: pd.Series, draw: Draw, margin: float) -> pd.DataFrame:
    """Per deadline: mean, 95 % interval, the larger p-value of the two one-sided tests against -margin and +margin, whether it
    passes, and against: whether it is clearly outside the margin, on either side."""
    parts = _per_deadline(d)
    draws = [[draw(x, np.random.default_rng(s)) for _, x in parts] for s in SEEDS]
    p = np.array([[max(p_one_sided(z + margin), p_one_sided(margin - z)) for z in one] for one in draws]).max(axis=0)
    outside = np.array([[2 * min(p_one_sided(z - margin), p_one_sided(-margin - z)) for z in one] for one in draws]).max(axis=0)
    ends = [interval(z) for z in draws[0]]
    return pd.DataFrame({"mean": weighting.layout_mean(d).to_numpy(), "low": [a for a, _ in ends], "high": [b for _, b in ends],
                         "p": p, "passes": p <= ALPHA, "against": outside <= ALPHA, "p_alone": p}, index=pd.Index([B for B, _ in parts], name="deadline_ms"))
