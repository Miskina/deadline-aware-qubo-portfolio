"""Validation. The selection of predictor and planner on validation (paper, Sec. 5; design note 20, §2): per (layout, deadline) the mean reported
loss over the batches, ranked among the candidates; the lowest mean rank over the cells is chosen."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from ..evaluation.results.tables import Policy, TableError

CELL = ["layout", "deadline_ms"]


def _candidates() -> tuple[str, ...]:
    out = [Policy("water_filling", "training_mean")]
    for p in ("forest", "knn"):
        out += [Policy("water_filling", p), Policy("local_search", p, "water_filling", "no"), Policy("local_search", p, "water_filling", "yes")]
    return tuple(p.id for p in out)


CANDIDATES = _candidates()   # the run's seven, in the order that breaks the last ties (its model names, then its policies)


@dataclass(frozen=True)
class Selection:
    """cells: per (layout, deadline, policy) mean, size, rank; ranks: per policy mean_rank, cells_first, mean_loss, best first."""
    cells: pd.DataFrame
    ranks: pd.DataFrame

    @property
    def chosen(self) -> str:
        return str(self.ranks.policy.iloc[0])


def select(batches: pd.DataFrame, candidates: Sequence[str] = CANDIDATES) -> Selection:
    """The selection on a batch table (validation) from the batch losses. Equal means share the average rank; equal mean ranks:
    more cells ranked first, then the candidates' order."""
    if set(batches.split) != {"validation"}:
        raise TableError("the selection reads validation batches only")
    x = batches.loc[batches.policy.isin(candidates)].sort_values([*CELL, "policy", "batch"], kind="stable")
    if bool(x.loss.isna().to_numpy().any()):
        raise TableError("a batch loss is missing")
    if x.duplicated([*CELL, "policy", "batch"]).any():
        raise TableError("a batch occurs twice for a candidate")
    if (x.groupby([*CELL, "batch"]).policy.size() != len(candidates)).any() or set(x.policy) != set(candidates):
        raise TableError("a batch lacks a candidate")
    cells = pd.DataFrame(x.groupby([*CELL, "policy"]).loss.agg(["mean", "size"])).reset_index()
    cells["rank"] = cells.groupby(CELL)["mean"].rank(method="average")
    first = cells["rank"].eq(1).groupby(cells.policy).sum()
    g = cells.groupby("policy")
    ranks = pd.DataFrame({"mean_rank": g["rank"].mean(), "cells_first": first, "mean_loss": g["mean"].mean()}).reset_index()
    ranks["order"] = ranks.policy.map({c: i for i, c in enumerate(candidates)})
    ranks = ranks.sort_values(["mean_rank", "cells_first", "order"], ascending=[True, False, True], kind="stable")
    return Selection(cells, ranks.drop(columns="order").reset_index(drop=True))
