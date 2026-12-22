"""The oracle over every whole number of iterations (paper, App. B; design note 21): the smallest reported loss any plan could
give a batch, with the whole deadline and no decision time.

It is clairvoyant: it reads the measured profiles and measured call times of the very jobs it plans for. A diagnostic lower
bound for the policies, never deployable.

At a loss level z a job is served when its calls pool RANK draws at or below the gap of z. Of a pair only the shortest N with r
such draws can matter, r = 1..RANK, so serving every job at z is an integer program with few candidates: whole copies of each,
RANK draws per job, the deadline per device. The smallest z is found by bisection. N = 0 (the set-up alone, the start states) is
allowed, and a job may stay without a call (its zero value).
"""
from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.optimize import Bounds, LinearConstraint, milp

from .. import gap
from ..data.profiles import Profile, at
from ..scheduling.problem import RANK
from ..scheduling.shared import longest_call

EPS = 1e-12         # gap units: ties at a level
TOL = 1e-6          # points of loss: the bisection's end
LIMIT_S = 60.0      # per batch, over all its programs
LOAD_TOL = 1e-6     # share of the deadline: the solver's feasibility tolerance


class TimeLimit(Exception):
    """The solver did not decide a level in the time left."""


@dataclass(frozen=True)
class Pair:
    """One configuration on one device for one job: its measured gaps (the RANK lowest runs per count) and call time F + s N."""
    profile: Profile
    device: int
    configuration: str
    setup_ms: float
    iteration_ms: float

    def time_ms(self, N: int) -> float:
        return self.setup_ms + self.iteration_ms * N


@dataclass(frozen=True)
class Job:
    """A job: its pairs whose set-up fits the deadline, its zero value and its loss references g* (best) and g_rand (random)."""
    pairs: tuple[Pair, ...]
    zero_value: float
    best: float
    random: float

    def level_gap(self, z: float) -> float:
        """The gap whose loss is z."""
        return self.best + z / 100 * (self.random - self.best)

    def loss(self, value: float) -> float:
        return float(gap.loss(value, self.best, self.random))


@dataclass(frozen=True)
class OracleCall:
    job: int
    pair: Pair
    N: int
    copies: int


@dataclass(frozen=True)
class Optimum:
    """loss: the plan's; bound: the largest level shown infeasible (0 if none), at most TOL below the loss unless stopped;
    programs: integer programs decided; stopped: the time limit ended the search."""
    loss: float
    bound: float
    plan: tuple[OracleCall, ...]
    programs: int
    stopped: bool


def shortest(profile: Profile, level: float, longest: int) -> dict[int, int]:
    """{N: draws at or below `level`} of the shortest N <= longest with r such draws, r = 1..RANK."""
    counts, rows = profile.grid[1:], profile.runs[1:]
    out: dict[int, int] = {}
    at_start = int(np.searchsorted(profile.runs[0], level, side="right"))
    if at_start:
        out[0] = at_start
    below = rows <= level
    for r in range(at_start, RANK):
        if not below[:, r].any():
            break
        k = int(below[:, r].argmax())
        n = int(counts[k])
        if k:   # draw r crosses the level between two counts: guess from the log-linear crossing, then bisect on the reading itself
            above, under = rows[k - 1, r], rows[k, r]
            log_lo, log_hi = math.log(counts[k - 1]), math.log(counts[k])
            lo, hi = int(counts[k - 1]), n
            guess = int(math.exp(log_lo + (above - level) / (above - under) * (log_hi - log_lo)))
            for c in (guess - 1, guess + 2):
                if lo < c < hi:
                    lo, hi = (c, hi) if at(profile, c)[r] > level else (lo, c)
            while hi - lo > 1:
                c = (lo + hi) // 2
                lo, hi = (c, hi) if at(profile, c)[r] > level else (lo, c)
            n = hi
        if n <= longest:
            out[n] = r + 1
    return out


def at_level(jobs: Sequence[Job], B: float, devices: int, z: float, limit_s: float) -> tuple[OracleCall, ...] | None:
    """Calls that serve every job at loss z within B, or None if there are none; TimeLimit if the solver did not decide."""
    calls: list[tuple[int, Pair, int, int]] = []   # job, pair, N, draws
    need: list[int] = []
    for j, job in enumerate(jobs):
        level = job.level_gap(z) + EPS
        if job.zero_value <= level:
            continue
        mine = [(j, p, N, draws) for p in job.pairs
                for N, draws in shortest(p.profile, level, longest_call(B, p.setup_ms, p.iteration_ms)).items()]
        if not mine:
            return None
        need.append(j)
        calls += mine
    if not need:
        return ()
    M = np.zeros((devices + len(need), len(calls)))
    for x, (j, p, N, draws) in enumerate(calls):
        M[p.device, x] = p.time_ms(N) / B
        M[devices + need.index(j), x] = draws
    lower = np.r_[np.full(devices, -np.inf), np.full(len(need), RANK)]
    upper = np.r_[np.ones(devices), np.full(len(need), np.inf)]
    found = milp(np.zeros(len(calls)), integrality=np.ones(len(calls)), bounds=Bounds(0, RANK),
                 options={"time_limit": limit_s}, constraints=LinearConstraint(M, lower, upper))
    if found.status == 2:
        return None
    if found.x is None:
        raise TimeLimit
    copies = np.round(found.x).astype(int)
    if (M[:devices] @ copies).max() > 1 + LOAD_TOL or (M[devices:] @ copies).min() < RANK:
        raise RuntimeError("the rounded solution breaks a constraint")
    return tuple(OracleCall(calls[x][0], calls[x][1], calls[x][2], int(copies[x])) for x in np.flatnonzero(copies))


def job_losses(jobs: Sequence[Job], plan: Sequence[OracleCall]) -> list[float]:
    """Each job's loss under the plan: its RANK-th lowest pooled draw, its zero value without a call."""
    out = []
    for j, job in enumerate(jobs):
        draws = [np.repeat(at(c.pair.profile, c.N), c.copies) for c in plan if c.job == j]
        out.append(job.loss(float(np.sort(np.concatenate(draws))[RANK - 1]) if draws else job.zero_value))
    return out


def solve(jobs: Sequence[Job], B: float, devices: int, tol: float = TOL, limit_s: float = LIMIT_S) -> Optimum:
    """The plan of least batch loss, by bisection on the level."""
    end = time.perf_counter() + limit_s
    plan: tuple[OracleCall, ...] = ()
    programs, lo, z, hi = 0, 0.0, 0.0, max(job_losses(jobs, ()))
    while hi - lo > tol:
        left = end - time.perf_counter()
        try:
            if left <= 0:
                raise TimeLimit
            new = at_level(jobs, B, devices, z, left)
        except TimeLimit:
            return Optimum(hi, lo, plan, programs, True)
        programs += 1
        if new is None:
            lo = z
        else:
            value = max(job_losses(jobs, new))
            if value > z + 1e-7:
                raise RuntimeError(f"a plan for level {z} has loss {value}")
            if value < hi:
                hi, plan = value, new
            elif z > 0:
                hi = min(hi, z)
        z = (lo + hi) / 2
    return Optimum(hi, lo, plan, programs, False)


def below_bound(losses: npt.ArrayLike, bounds: npt.ArrayLike, tol: float = TOL) -> np.ndarray:
    """True where a policy's batch loss is below the oracle's bound by more than tol: impossible if both are right."""
    return np.asarray(losses, np.float64) < np.asarray(bounds, np.float64) - tol
