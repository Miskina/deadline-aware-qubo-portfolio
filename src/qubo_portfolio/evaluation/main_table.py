"""The paper's main table (design note 23): the mean reported loss of six methods per deadline, every layout weighted the same, and
each method's paired difference to the chosen one."""
from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd

from .export import MAIN_TABLE, METHODS
from .results.tables import wide
from .statistics import weighting
from .statistics.bootstrap_as_run import sequential_intervals

NAMES: dict[str, str] = dict(zip(MAIN_TABLE, ("static portfolio", "Modos adapted", "training mean x copies", "forest x water-filling",
                              "forest x copies, empty plan", "forest x copies (selected)")))   # the run's row names
CHOSEN = MAIN_TABLE[-1]
ROUNDS = 4000


def losses(batches: pd.DataFrame, run: str) -> pd.DataFrame:
    """(layout, deadline_ms, batch) x method: the batch losses of one split, paired."""
    return wide(batches, {m: (run, METHODS[m].id) for m in MAIN_TABLE})


def means(W: pd.DataFrame) -> pd.DataFrame:
    """method x deadline, and the plain mean over the deadlines."""
    T = weighting.layout_mean(W).T
    T["mean"] = T.mean(axis=1)
    return T


def differences(W: pd.DataFrame) -> pd.DataFrame:
    """method, deadline_ms, difference to the chosen method (pp), 95 % interval over batches within layouts, and in how many cells
    the chosen method's mean is lower. The intervals use the run's draws (one generator, methods then deadlines)."""
    keys, cells = [], []
    chosen = cast(pd.Series, W[CHOSEN])
    for m in MAIN_TABLE[:-1]:
        other = cast(pd.Series, W[m])
        d = other - chosen
        for B, g in d.groupby("deadline_ms"):
            keys.append((m, B, weighting.cells_lower(chosen, other)))
            cells.append([x.to_numpy() for _, x in g.groupby("layout")])
    intervals = sequential_intervals(cells, np.random.default_rng(0), ROUNDS)
    return pd.DataFrame([(m, B, float(np.mean([e.mean() for e in ds])), lo, hi, n) for (m, B, n), ds, (lo, hi) in zip(keys, cells, intervals)],
                        columns=pd.Index(["method", "deadline_ms", "difference", "low", "high", "cells_lower"]))


def text(W: pd.DataFrame) -> str:
    """The table as the run printed it: means, differences, medians and 90th percentiles."""
    N = W.rename(columns=NAMES).rename_axis(columns="row", index={"deadline_ms": "budget_ms"})
    out = ["mean reported loss, %\n" + means(W).rename(index=NAMES).rename_axis(index="row", columns="budget_ms").round(3).to_string(),
           "\ndifference to the selected pair, percentage points [95% over batches]"]
    D = differences(W)
    for m in MAIN_TABLE[:-1]:
        g = D.loc[D.method == m]
        cells = "; ".join(f"{B / 1000:g} s {d:+.3f} [{lo:+.3f}, {hi:+.3f}]" for B, d, lo, hi in zip(g.deadline_ms, g.difference, g.low, g.high))
        out.append(f"  {NAMES[m]}: {cells}; selected lower in {g.cells_lower.iloc[0]} of {len(weighting.cell_means(W))} cells")
    out.append("\nmedian over batches, %\n" + N.groupby("budget_ms").median().T.round(4).to_string())
    out.append("\n90th percentile over batches, %\n" + N.groupby("budget_ms").quantile(.9).T.round(3).to_string())
    return "\n".join(out)
