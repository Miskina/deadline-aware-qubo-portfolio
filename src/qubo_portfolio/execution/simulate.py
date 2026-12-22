"""Running a schedule on the stored profiles with measured call times, and the value a job reports (paper, App. B, "At launch",
"At the deadline", "What a job reports").

Launch decisions use planned times only (with margins); measured times advance the clocks. A call that cannot finish by the
deadline is cut there and keeps the iterations it completed, provided its set-up ended in time; on the FPGA it keeps its last
whole block of ten.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from ..scheduling.problem import RANK, Batch, Call, Schedule

TIME_TOL = 1e-9   # ms: a planned time fits the time left, and a call ends by the deadline, up to this


@dataclass(frozen=True)
class Executed:
    """One call as executed: launched with N_launched iterations (-1: not launched), read at N_read (-1: no draws)."""
    job: str
    call: Call
    N_launched: int
    N_read: int


@dataclass(frozen=True, eq=False)
class Measured:
    """What a simulation knows that a planner does not: F, s (jobs, configurations) the measured set-up and per-iteration ms."""
    F: np.ndarray
    s: np.ndarray


def at_launch(batch: Batch, j: int, call: Call, clock: float) -> int:
    """App. B (i)-(iii): the N a call is launched with when its device's clock reads `clock` ms; -1 when it is not launched.

    (i) as planned if its planned time fits B - clock; (ii) else the largest N' whose planned time fits, down to 0 (a multiple of
    the granularity); (iii) not launched if not even its planned set-up fits."""
    c = batch.index[call.configuration]
    left = batch.deadline_ms - clock
    if batch.planned_ms(j, call) <= left + TIME_TOL:
        return call.N
    setup = batch.setup_ms(j, c)
    if setup > left + TIME_TOL:
        return -1
    g = int(batch.granularity[c])
    return min(call.N, (int(math.floor(max(left - setup, 0.0) / batch.iteration_ms(j, c))) // g) * g)


def at_deadline(batch: Batch, c: int, launched: int, clock: float, F: float, s: float) -> int:
    """App. B "At the deadline": the iterations a call launched at `clock` with `launched` iterations has completed by B, a whole
    number of blocks; -1 if its set-up had not ended by B. A call that ends by B keeps all of them."""
    B = batch.deadline_ms
    if clock + F + s * launched <= B + TIME_TOL:
        return launched
    if B - clock < F - TIME_TOL:
        return -1
    g = int(batch.granularity[c])
    return min(launched, (int(math.floor((B - clock - F) / s)) // g) * g)


def run(schedule: Schedule, batch: Batch, measured: Measured) -> list[Executed]:
    """Every device runs its calls back to back from D-hat: per call its launched and read N (`Executed`), device by device."""
    out: list[Executed] = []
    for calls in schedule.devices:
        clock = float(schedule.start_ms)
        for job, call in calls:
            j, c = batch.jobs.index(job), batch.index[call.configuration]
            F, s = measured.F[j, c], measured.s[j, c]
            launched = at_launch(batch, j, call, clock)
            read = -1
            if launched >= 0:
                read = at_deadline(batch, c, launched, clock, F, s)
                clock += F + s * launched
            out.append(Executed(job, call, launched, read))
    return out


def value(draws: Sequence[np.ndarray], zero_value: float, rank: int = RANK) -> float:
    """What a job reports: the rank-th lowest gap among the pooled draws of its calls (each array sorted, at least the `rank`
    lowest); fewer than `rank` draws (no call read): the gap of the zero assignment."""
    pooled = np.concatenate([np.asarray(d, np.float64)[:rank] for d in draws]) if draws else np.zeros(0)
    if len(pooled) < rank:
        return float(zero_value)
    return float(np.partition(pooled, rank - 1)[rank - 1])


def values(executed: list[Executed], batch: Batch, read: Callable[[int, str, int], np.ndarray]) -> dict[str, float]:
    """{job: value} of a run: read(j, configuration, N) gives the sorted draws of job j's call read at N."""
    reads: dict[str, list[np.ndarray]] = {job: [] for job in batch.jobs}
    for e in executed:
        if e.N_read >= 0:
            reads[e.job].append(read(batch.jobs.index(e.job), e.call.configuration, e.N_read))
    return {job: value(reads[job], batch.zero_values[j]) for j, job in enumerate(batch.jobs)}
