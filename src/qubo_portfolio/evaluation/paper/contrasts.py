"""Paired differences of batch losses between two methods as the paper prints them: the mean with every layout weighted the same,
and its intervals over families (of the chosen method's worst job) and over batches, drawn as the paper drew them."""
from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import pandas as pd

from ..export import METHODS
from ..loss import batch_rows
from ..results.tables import devices
from ..statistics import weighting
from ..statistics.bootstrap_as_run import any_family_interval, batch_interval, cluster_interval
from .style import LAYOUTS, of

Interval = tuple[float, float]
OBSERVATION = ["layout", "deadline_ms", "batch"]


@dataclass(frozen=True)
class Contrast:
    """Mean of first - second (percentage points of batch loss) and its two 95 % intervals."""
    mean: float
    family: Interval
    batch: Interval

    @property
    def batches_only(self) -> bool:
        """The interval over batches excludes zero, the one over families does not (the paper's dagger)."""
        return excludes_zero(self.batch) and not excludes_zero(self.family)


def excludes_zero(x: Interval) -> bool:
    return x[0] > 0 or x[1] < 0


def contrast(losses: pd.DataFrame, families: pd.Series, first: str, second: str, deadline_ms: int, keep: pd.Series | None = None) -> Contrast:
    """losses: (layout, deadline_ms, batch) x method; families: per observation; keep: per observation, which ones to use."""
    d = cast(pd.Series, (losses[first] - losses[second]).xs(deadline_ms, level="deadline_ms", drop_level=False))
    if keep is not None:
        d = cast(pd.Series, d.loc[keep.reindex(d.index)])
    layouts = list(LAYOUTS)
    return Contrast(float(weighting.layout_mean(d).iloc[0]), cluster_interval(d, families.reindex(d.index), layouts),
                    batch_interval(d, {x: devices(x) for x in layouts}, layouts))


def without_worst(losses: pd.DataFrame, first: str, second: str, fraction: float = .01) -> pd.Series:
    """Which observations stay when, per deadline, the worst `fraction` of batches of either method are left out."""
    keep = pd.Series(True, index=losses.index)
    for _, x in losses.groupby("deadline_ms"):
        n = round(fraction * len(x))
        for m in (first, second):
            keep.loc[of(x, m).nlargest(n).index] = False
    return keep


def by_grouping(losses: pd.DataFrame, jobs: pd.DataFrame, method: str, chosen: str, deadline_ms: int) -> dict[str, Interval]:
    """The interval of method - chosen when the bootstrap draws families of the chosen method's worst job, families of the other
    method's, instances of the chosen method's worst job, batches, or every family of a batch. jobs: job rows of the two with the paper's order
    among equally bad jobs (tie_order.paper_order)."""
    d = cast(pd.Series, (losses[method] - losses[chosen]).xs(deadline_ms, level="deadline_ms", drop_level=False))
    own, other = worst_jobs(jobs, chosen), worst_jobs(jobs, method, "source_order")
    rows = jobs.loc[jobs.policy == METHODS[chosen].id]
    families = rows.groupby(OBSERVATION).family.agg(frozenset).reindex(d.index)
    layouts = list(LAYOUTS)
    return {"family, chosen": cluster_interval(d, own.worst_family.reindex(d.index), layouts),
            "family, comparator": cluster_interval(d, other.worst_family.reindex(d.index), layouts),
            "instance, chosen": cluster_interval(d, own.worst_instance.reindex(d.index), layouts),
            "batch": batch_interval(d, {x: devices(x) for x in layouts}, layouts),
            "all families": any_family_interval(d, list(families), layouts)}


def worst_jobs(jobs: pd.DataFrame, method: str, order: str = "position") -> pd.DataFrame:
    """worst_instance and worst_family of a method per observation; equal losses: the first in the batch, or in the paper's order
    (tie_order.paper_order), which differs for some one-call plans."""
    rows = batch_rows(cast(pd.DataFrame, jobs.loc[jobs.policy == METHODS[method].id]), order).set_index(OBSERVATION).sort_index()
    return cast(pd.DataFrame, rows[["worst_instance", "worst_family"]])
