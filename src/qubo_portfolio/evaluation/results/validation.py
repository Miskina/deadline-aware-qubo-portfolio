"""Which batches a comparison must rest on, taken from the data set descriptions and not from the results (design note 30): a result
that lacks a layout, a batch or a policy, or was made on other jobs, is refused before anything is computed from it."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from ...data import batches, portfolio
from .tables import SEP, TableError

DEADLINES = (500, 1000, 2000, 3000, 5000)                          # ms, the paper's
LAYOUTS = ("cpu_gpu", "cpu_gpu_strix", "cpu_strix", "cpu_fpga", "cpu_gpu_fpga", "cpu_gpu_strix_fpga")   # the main comparison's
THREE = ("cpu_gpu", "cpu_gpu_strix", "cpu_gpu_strix_fpga")         # the studies' layouts
KEY = ["workload", "layout", "deadline_ms", "batch"]


class Setting(NamedTuple):
    """Jobs per device, the layout and the deadline."""
    workload: int
    layout: str
    deadline_ms: int


Jobs = Sequence[str]
Batches = Mapping[Setting, Sequence[Jobs]]


def planned(description: str, split: str, workload: int, layouts: Iterable[str], deadlines: Iterable[int] = DEADLINES) -> dict[Setting, Sequence[Jobs]]:
    """The batches of a data set description (datasets/<description>.json) at every layout and deadline."""
    out: dict[Setting, Sequence[Jobs]] = {}
    for x in layouts:
        members = batches.stored(description, split, workload * len(portfolio.layouts()[x]))
        if not members:
            raise TableError(f"{description}: no {split} batches for {x} at {workload} job(s) per device")
        out.update({Setting(workload, x, B): members for B in deadlines})
    return out


def members(jobs: pd.DataFrame, by: list[str]) -> pd.Series:
    """The ordered jobs of each batch as results.tables writes them, from job rows in the batches' order."""
    return jobs.groupby(by, sort=False).instance.agg(SEP.join).rename("jobs")


def check_observations(rows: pd.DataFrame, expected: Batches, policies: Iterable[str], what: str, policy: str = "policy") -> None:
    """Refuses `rows` (workload, layout, deadline_ms, batch, jobs, loss, `policy` and, if there, worst_family) unless every policy has
    exactly the expected batches, each once and with the expected jobs in order, a finite loss and a family."""
    want: dict[tuple[Any, ...], str] = {(*c, b): SEP.join(jobs) for c, all_jobs in expected.items() for b, jobs in enumerate(all_jobs)}
    policies = list(policies)
    if other := set(rows[policy]) ^ set(policies):
        raise TableError(f"{what}: policies missing or unexpected: {sorted(other)}")
    for p in policies:
        mine = rows.loc[rows[policy] == p]
        keys = list(mine[KEY].itertuples(index=False, name=None))
        found = dict(zip(keys, mine.jobs))
        where = f"{what}, {p}: {len(keys)} batches, {len(want)} expected"
        if len(found) < len(keys):
            raise TableError(f"{where}; twice: {next(k for i, k in enumerate(keys) if k in keys[:i])}")
        if differ := [*(k for k in want if k not in found), *(k for k in found if k not in want)]:
            raise TableError(f"{where}; {'missing' if differ[0] in want else 'unexpected'}: {differ[0]} (jobs per device, layout, ms, batch)")
        if wrong := next((k for k in want if found[k] != want[k]), None):
            raise TableError(f"{where}; other jobs in {wrong}: {found[wrong]}, expected {want[wrong]}")
        if not np.isfinite(mine.loss.to_numpy(np.float64)).all():
            raise TableError(f"{where}; a loss is not a finite number")
        if "worst_family" in mine and bool(mine.worst_family.isna().any()):
            raise TableError(f"{where}; a worst job without a family")
