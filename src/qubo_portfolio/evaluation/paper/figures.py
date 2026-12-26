"""The series the paper's figures show: Figure 1 (a batch and its plan), Figure 2 (a trace and the measured profile, job loss) and Figure 10
(calls per job). Figures 8 and 9 are in `change_figures`, Figure 11 in `reachable`."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ... import gap
from ...data.profiles import Profile, at
from ...scheduling.problem import RANK, Batch, Call, Plan
from ...scheduling.sequencing import LaunchOrder

POOLS = {"mqlib": "Max-Cut", "generated": "generated"}
CATEGORIES = ("1 call", "2 calls, same algorithm", "2 calls, mixed algorithms", "3+ calls, same algorithm", "3+ calls, mixed algorithms")
OBSERVATION = ["deadline_ms", "layout", "batch"]
PLAN_BATCH = ("cpu_gpu", 1000, 41)          # Figure 1: layout, deadline (ms), batch of the test split
TRACE_INSTANCE = ("mqlib", "g001124")       # Figure 2: pool, instance
TRACE_ALGORITHMS = {"SA": "sa", "dSB": "dsb"}


@dataclass(frozen=True)
class Bar:
    """A call on its device's time line, planned times in ms."""
    device: str
    job: str
    call: Call
    start_ms: float
    end_ms: float


def plan_bars(plan: Plan, batch: Batch) -> list[Bar]:
    """Figure 1: every call of the plan in launch order, from the end of the decision."""
    out: list[Bar] = []
    for device, calls in zip(batch.devices, LaunchOrder().schedule(plan, batch).devices):
        clock = batch.decision_ms
        for job, call in calls:
            ms = batch.planned_ms(batch.jobs.index(job), call)
            out.append(Bar(device, job, call, clock, clock + ms))
            clock += ms
    return out


def trace_and_profile(trace: np.ndarray, profile: Profile, bound: tuple[float, float], references: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Figure 2: the job loss of the 11th lowest energy after N = 1, 2, ... iterations of one long call (trace: energies, iterations x
    runs, row 0 the start) and of a call of N iterations (the profile), NaN where no call of N iterations was run."""
    N = np.arange(1, len(trace))
    of_trace = np.partition(trace[1:], RANK - 1, axis=1)[:, RANK - 1]
    of_calls = np.full(len(N), np.nan)
    measured = np.intersect1d(profile.grid, N)
    of_calls[measured - 1] = at(profile, measured)[:, RANK - 1]
    first, second = (gap.loss(gap.gap(x, *bound), *references) for x in (of_trace, of_calls))
    return first, second


def bars_table(bars: Sequence[Bar], jobs: Sequence[str]) -> pd.DataFrame:
    """Figure 1's calls; job: its number in the batch, from 1."""
    rows = [(b.device, jobs.index(b.job) + 1, b.job, b.call.configuration, b.call.N, b.start_ms, b.end_ms) for b in bars]
    return pd.DataFrame(rows, columns=pd.Index(["device", "job", "instance", "configuration", "iterations", "start_ms", "end_ms"]))


def calls_per_job(calls: pd.DataFrame, pools: Mapping[str, str]) -> pd.DataFrame:
    """One row per planned job: deadline_ms, layout, batch, instance, pool, calls, algorithms (distinct), planned_ms (summed over its
    calls). calls: the rows of one method, with their planned times."""
    g = calls.assign(algorithm=calls.configuration.str.split("/").str[0]).groupby([*OBSERVATION, "instance"])
    x = pd.DataFrame({"calls": g.size(), "algorithms": g.algorithm.nunique(), "planned_ms": g.planned_ms.sum()}).reset_index()
    return x.assign(pool=x.instance.map(pools))


def category(calls: int, algorithms: int) -> str:
    if calls == 1:
        return CATEGORIES[0]
    return CATEGORIES[(1 if calls == 2 else 3) + (algorithms > 1)]


def call_allocation(jobs: pd.DataFrame, deadlines: Sequence[int]) -> pd.DataFrame:
    """Figure 10: pool, deadline_s, category, jobs, share_percent, the jobs of all layouts pooled."""
    x = jobs.assign(category=[category(c, a) for c, a in zip(jobs.calls, jobs.algorithms)])
    n = x.groupby(["pool", "deadline_ms", "category"]).size()
    total = x.groupby(["pool", "deadline_ms"]).size()
    keys = [(p, B, c) for p in POOLS for B in deadlines for c in CATEGORIES]
    counts = [int(v) for v in n.reindex(pd.MultiIndex.from_tuples(keys), fill_value=0)]
    rows = [(POOLS[p], B / 1000, c, k, 100 * k / total[p, B]) for (p, B, c), k in zip(keys, counts)]
    return pd.DataFrame(rows, columns=pd.Index(["pool", "deadline_s", "category", "jobs", "share_percent"]))


def several_calls(jobs: pd.DataFrame) -> pd.DataFrame:
    """deadline x pool: the share (%) of jobs with more than one call."""
    return (100 * (jobs.calls > 1)).groupby([jobs.deadline_ms, jobs.pool]).mean().unstack()


def device_time_in_mixed_batches(jobs: pd.DataFrame) -> pd.DataFrame:
    """deadline x pool: in batches with jobs of both pools, the mean planned time of a job of each (summed over its calls), averaged
    over those batches, ms; and their number."""
    per = jobs.groupby([*OBSERVATION, "pool"]).planned_ms.mean().unstack().dropna()
    g = per.groupby("deadline_ms")
    return g.mean().assign(batches=g.size())
