"""From a job's value to a batch's loss (paper, Sec. 5 "The reported loss"; design note 14, §3).

job loss    100 (g - g*) / (g_rand - g*) % (gap.loss), raw: a job can be slightly better than g* by rounding (negative loss)
batch loss  the largest job loss of the batch, as it is
worst job   the job with the largest job loss, the first in the given order on ties; job losses at or below zero (as good as g*, up to
            rounding) all tie, so rounding does not choose. The paper's family intervals depend on this rule. The paper's statistics (sim_numbers.py,
            results_figures.py) took the first in the order of their export file; for the chosen policy that is the original
            position. New analyses use the original position (`order="position"`); `order="source_order"` reproduces the scripts
            for comparators whose exported rows are in another order.
"""
from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

from .. import gap
from .results.tables import RESULT, TableError


def job_loss(value: npt.ArrayLike, best: npt.ArrayLike, random: npt.ArrayLike) -> np.ndarray:
    """The reported loss in % of jobs with gaps `value`: gap.loss with per-job references; refuses an instance whose g_rand is
    not above g* (no denominator)."""
    b, r = np.asarray(best, np.float64), np.asarray(random, np.float64)
    if (~(r > b)).any():
        raise TableError("a reference with g_rand <= g*: the reported loss is undefined")
    return gap.loss(value, b, r)


def batch_loss(job_losses: npt.ArrayLike) -> float:
    """The batch's loss: its worst job's; missing if any job's loss is missing."""
    x = np.asarray(job_losses, np.float64)
    if len(x) == 0:
        raise TableError("a batch without jobs")
    return float("nan") if np.isnan(x).any() else float(x.max())


def worst_position(job_losses: npt.ArrayLike) -> int:
    """Index of the first largest job loss (in the order that breaks ties); job losses at or below zero tie."""
    x = np.asarray(job_losses, np.float64)
    if np.isnan(x).any():
        raise TableError("a job loss is missing: no worst job")
    return int(np.argmax(np.maximum(x, 0.0)))


def batch_rows(jobs: pd.DataFrame, order: str = "position") -> pd.DataFrame:
    """Per result of a job table: loss (the largest job loss), worst_position, worst_instance and worst_family (the first in `order`, job losses at or below zero tie),
    max_regret (missing if a job's regret is), calls (planned, summed), fallbacks (jobs without draws), n_jobs, jobs (by position)."""
    if order not in ("position", "source_order"):
        raise ValueError(order)
    j = jobs.sort_values([*RESULT, order], kind="stable").reset_index(drop=True)
    if bool(j[order].isna().to_numpy().any()):
        raise TableError(f"job rows without {order}")
    if bool(j.loss.isna().to_numpy().any()):
        raise TableError("a job loss is missing: no worst job")
    keys = [j[k] for k in RESULT]
    g = j.groupby(keys, sort=False)
    first = j.loss.clip(lower=0).groupby(keys, sort=False).idxmax().to_numpy()
    out = pd.DataFrame(g.agg(loss=("loss", "max"), n_jobs=("instance", "size")))
    w = j.loc[first]
    out["worst_position"] = w.position.to_numpy()
    out["worst_instance"] = w.instance.to_numpy()
    out["worst_family"] = w.family.to_numpy()

    def total(column: str, how: str) -> pd.Series:
        missing = j[column].isna().groupby(keys, sort=False).any()
        return getattr(g[column], how)().where(~missing)
    out["max_regret"] = total("regret", "max").astype("float64")
    out["calls"] = total("planned_calls", "sum").astype("Int64")
    out["fallbacks"] = total("fallback", "sum").astype("Int64")
    by_pos = jobs.sort_values([*RESULT, "position"], kind="stable").groupby(RESULT, sort=False).instance.agg("|".join)
    return out.reset_index().merge(by_pos.rename("jobs").reset_index(), on=RESULT, validate="one_to_one")
