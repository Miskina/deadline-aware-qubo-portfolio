"""Live runs read from their stored files (design note 25): what each job reported on the devices, and the simulation of the same
plan from the same start. No device is used.

A live folder holds plan.json (per batch: deadline, start, jobs, per device its calls), calls.csv (per call the iterations it was
launched with and completed, and its end on the batch's clock), devices.csv (when each device ended) and
batches/<layout>_<deadline>_<batch>/energies.npz (per call "<job>|<k>" the energies of its runs)."""
from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .. import gap
from ..data.tables import read_exact
from ..execution import simulate
from ..scheduling.problem import RANK, Batch, Call, Plan, plan_of
from ..scheduling.sequencing import LaunchOrder

CLOCK_TOL = 1e-9   # ms


@dataclass(frozen=True)
class Sent:
    """A batch and the plan sent to the devices, under the name its files have. start_ms is the live start as
    recorded; the batch carries it as its decision time (equal up to the last bit)."""
    key: str
    layout: str
    start_ms: float
    batch: Batch
    plan: Plan


BatchOf = Callable[[str, tuple[str, ...], float, float], Batch]   # (layout, jobs, deadline_ms, planning_ms) -> the planner's batch


def read_plan(folder: Path, batch_of: BatchOf) -> tuple[str, list[Sent]]:
    """(the run's "model x policy", what was sent) of a live folder."""
    p = json.loads((folder / "plan.json").read_text())
    out = []
    for b in p["batches"]:
        calls: dict[str, list[Call]] = {j: [] for j in b["jobs"]}
        for d in b["devices"]:
            for c in d["calls"]:
                calls[c["job"]].append(Call(int(d["slot"]), c["configuration"], int(c["N"])))
        deadline = float(b["budget_ms"])
        batch = batch_of(b["layout"], tuple(b["jobs"]), deadline, deadline - float(b["start_ms"]))
        out.append(Sent(b["key"], b["layout"], float(b["start_ms"]), batch, plan_of(calls)))
    return f"{p['source']['model']} x {p['source']['policy']}", out


def draws(energies: np.ndarray, L_Q: float, C_Q: float) -> np.ndarray:
    """The sorted gaps of a call's runs; a run without a result (NaN) comes last."""
    g = gap.gap(energies, L_Q, C_Q)
    return np.sort(np.where(np.isfinite(g), g, np.inf))


def was_read(launched: int, completed: int, end_ms: float, deadline_ms: float) -> bool:
    """A launched call gives draws unless it had completed no iteration when the deadline passed (its set-up was still running)."""
    return launched >= 0 and not (completed == 0 and end_ms > deadline_ms + CLOCK_TOL)


def read_calls(folder: Path, sent: list[Sent], bounds: Mapping[str, tuple[float, float]]) -> Iterator[dict[str, Any]]:
    """Every call of the folder: batch, job, k, configuration, N (launched), read, and `lowest`, its sorted gaps (None: not launched)."""
    c = read_exact(folder / "calls.csv")
    by_batch = dict(iter(c.groupby("batch", sort=False)))
    for b in sent:
        g = by_batch[b.key]
        with np.load(folder / "batches" / b.key.replace("|", "_") / "energies.npz") as E:
            for job, k, conf, N, stopped, done, end in zip(g.job, g.k, g.configuration, g.N, g.part_stopped, g.N_done, g.end_clock_ms):
                launched = int(N)
                completed = int(done) if stopped == 1 else launched
                yield dict(batch=b.key, job=job, k=int(k), configuration=conf, N=launched,
                           read=was_read(launched, completed, end, b.batch.deadline_ms),
                           lowest=draws(E[f"{job}|{k}"], *bounds[job]) if launched >= 0 else None)


def live_values(calls: list[dict[str, Any]], sent: list[Sent], zero: Mapping[str, float]) -> dict[tuple[str, str], float]:
    """{(batch, job): what it reported}: the 11th lowest gap over its read calls; without 11 results, the gap of the zero assignment."""
    read: dict[tuple[str, str], list[np.ndarray]] = {}
    for c in calls:
        if c["read"]:
            read.setdefault((c["batch"], c["job"]), []).append(c["lowest"][:RANK])
    out = {}
    for b in sent:
        for j in b.batch.jobs:
            v = simulate.value(read.get((b.key, j), []), zero[j])
            out[(b.key, j)] = v if np.isfinite(v) else float(zero[j])
    return out


def simulated_values(b: Sent, measured: simulate.Measured, read: Callable[[int, str, int], np.ndarray]) -> dict[str, float]:
    """The same plan run by the simulator from the live start, in the launch order that start gives."""
    return simulate.values(simulate.run(LaunchOrder().schedule(b.plan, b.batch), b.batch, measured), b.batch, read)


def ends(folder: Path, sent: list[Sent]) -> pd.DataFrame:
    """Per batch: start_ms, end_ms (its last device's) and late_ms past the deadline."""
    end = read_exact(folder / "devices.csv").groupby("batch").end_ms.max()
    rows = [(b.key, b.layout, b.batch.deadline_ms, b.start_ms, end[b.key], max(0.0, end[b.key] - b.batch.deadline_ms)) for b in sent]
    return pd.DataFrame(rows, columns=pd.Index(["batch", "layout", "budget_ms", "start_ms", "end_ms", "late_ms"]))


def lateness(late: pd.DataFrame) -> pd.DataFrame:
    """Per deadline: `share`, the percentage of batches past the deadline with every layout weighted the same, and `longest`, the
    largest delay in % of the deadline."""
    s = (late.late_ms > 0).groupby([late.budget_ms, late.layout]).mean().groupby("budget_ms").mean()
    m = late.groupby("budget_ms").late_ms.max()
    return pd.DataFrame({"share": 100 * s, "longest": 100 * m / m.index.to_numpy()})
