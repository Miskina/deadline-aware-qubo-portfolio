"""The local search (paper, Algorithm 1 `alg:copies`, Sec. 4.3) for the planning problem (eq. copies-value): minimise
V-hat = E[max_j Z_j], the expected largest regret over the jobs, each job behaving like one of its possible profiles with that
profile's weight, the jobs independent.

In possible profile l a job's calls S have the value val_l(S), the RANK-th lowest of the profile's draws pooled over the calls
(identical calls count their draws twice), and the reference b_l, the profile's best value of one call that fits B'; the regret
is val_l(S) - b_l (v_j - b_l for a job without a call).

The search works on one `JobState` per job (built by `job_state`: the job's candidate calls, what is needed to value them in
each possible profile, and its current calls S_j). The candidates' references follow a reference rule, as in water-filling:
`all_pairs` (as run, the default) or `pairs_that_fit` (as the paper). The named starts and local searches of the comparisons of
design note 12 (WF3) are the study's, in experiments/planner_variants/variants.py.

Kept for speed, inside the functions below: the RANK-th lowest of a pool plus one more call without merging (`kth_with`); for a
job, the expected maximum of the other jobs' regrets as one piecewise-linear curve (`ExpectedMax.others`), so that all of the
job's moves are valued by one interpolation; each job's moves kept until its calls change; candidate calls dominated by a shorter
one of the same pair dropped.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .problem import (
    RANK,
    Batch,
    Call,
    Plan,
    Planned,
    Planner,
    PossibleProfiles,
    Prediction,
    calls,
    plan_of,
)
from .shared import longest_call
from .waterfill import ReferenceRule, WaterFilling, all_pairs, lower_each_device

RATIO = 1.5  # candidate lengths: the powers of 1.5, rounded
MIN_GAIN = 1e-6  # epsilon of Algorithm 1
TIME_TOL = 1e-9  # ms: a call fits the free time of its device up to this
DOMINANCE_TOL = 1e-12  # a shorter call dominates a longer one if no lowest draw of any possible profile is larger by more
MAX_MOVES = 2000


def lengths(n_cap: int, ratio: float = RATIO) -> np.ndarray:
    """The candidate iteration counts of a pair: 0, 1, round(ratio^i) and n_cap, all at most n_cap (0 always: kept as stored)."""
    if n_cap < 1:
        return np.array([0])
    pts = {0, 1, int(n_cap)}
    x = 1.0
    while x < n_cap:
        pts.add(int(round(x)))
        x *= ratio
    return np.array(sorted(p for p in pts if p <= n_cap))


@dataclass(frozen=True)
class Moves:
    """Every change of one job alone, as arrays over the moves: the regrets R (moves, L) per possible profile; the candidate
    removed (out) and added (new), -1 for none; the device touched (dev); whether one device only is touched (one); the change
    of planned time (dt) and the time the move needs on that device (need)."""

    R: np.ndarray
    out: np.ndarray
    new: np.ndarray
    dev: np.ndarray
    one: np.ndarray
    dt: np.ndarray
    need: np.ndarray


@dataclass
class JobState:
    """The state of one job in the local search: its candidate calls, with what is needed to value them in each possible
    profile (the neighbours' 11 lowest draws, weights, references, the zero value), and its current calls S_j. Built by
    `job_state`; changed only through `set` and `apply`.

    calls, t (planned ms), device: the candidates; draws (L, n, RANK); weights (L,); reference (L,); zero_value; S: the chosen
    candidates in the order they were taken."""

    calls: list[Call]
    t: np.ndarray
    device: np.ndarray
    draws: np.ndarray
    weights: np.ndarray
    reference: np.ndarray
    zero_value: float
    S: list[int] = field(init=False)
    regret: np.ndarray = field(init=False)  # (L,): per possible profile the regret of S
    _moves: Moves | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        self.set([])

    def set(self, S: Sequence[int]) -> None:
        self.S = list(S)
        self.regret = (
            pooled_lowest(self.draws, self.S)[:, -1]
            if self.S
            else np.full(len(self.weights), self.zero_value)
        ) - self.reference
        self._moves = None

    def moves(self) -> Moves:
        """Every change of this job alone: add a candidate, exchange one of its calls for a candidate, or drop one of several
        calls (a job's last call is never dropped). Kept until the job's calls change.
        """
        if self._moves is None:
            n, R, out, new = len(self.t), [], [], []
            for s in [-1] + sorted(set(self.S)):
                rest = list(self.S)
                if s >= 0:
                    rest.remove(s)
                P = pooled_lowest(self.draws, rest)
                R.append((kth_with(P, self.draws) - self.reference[:, None]).T)
                out.append(np.full(n, s))
                new.append(np.arange(n))
                if s >= 0 and rest:
                    R.append((P[:, -1] - self.reference)[None])
                    out.append(np.array([s]))
                    new.append(np.array([-1]))
            out, new = np.concatenate(out), np.concatenate(new)
            t_out, t_new = np.where(out >= 0, self.t[out], 0.0), np.where(
                new >= 0, self.t[new], 0.0
            )
            d_out, d_new = np.where(out >= 0, self.device[out], -1), np.where(
                new >= 0, self.device[new], -1
            )
            self._moves = Moves(
                R=np.concatenate(R),
                out=out,
                new=new,
                dev=np.where(new >= 0, d_new, d_out),
                one=(out < 0) | (new < 0) | (d_out == d_new),
                dt=t_new - t_out,
                need=t_new - np.where(d_out == d_new, t_out, 0.0),
            )
        return self._moves

    def apply(self, i: int) -> None:
        S, m = list(self.S), self.moves()
        if m.out[i] >= 0:
            S.remove(m.out[i])
        if m.new[i] >= 0:
            S.append(int(m.new[i]))
        self.set(S)


def pooled_lowest(draws: np.ndarray, S: Sequence[int]) -> np.ndarray:
    """(L, RANK): per possible profile the RANK lowest of the draws pooled over the candidates S (all inf for none)."""
    if len(S) == 0:
        return np.full((draws.shape[0], RANK), np.inf)
    v = draws[:, list(S)].reshape(draws.shape[0], -1)
    return np.sort(np.partition(v, RANK - 1, axis=1)[:, :RANK], axis=1)


def kth_with(P: np.ndarray, W: np.ndarray) -> np.ndarray:
    """(L, n): the RANK-th lowest of the pool P (L, RANK, sorted) plus candidate c's draws W[:, c] (sorted), for every c, without
    merging: min over i of max(P_i, W_{RANK-i}), 1-based, with P_0 = W_0 = -inf."""
    L, n = P.shape[0], W.shape[1]
    Pp = np.concatenate([np.full((L, 1), -np.inf), P], axis=1)
    Wp = np.concatenate([np.full((L, n, 1), -np.inf), W], axis=2)
    return np.maximum(Pp[:, None, :], Wp[..., ::-1]).min(axis=2)


Atom = tuple[
    np.ndarray, np.ndarray
]  # one job's regret distribution: (regrets (L,), weights (L,))
OthersCurve = (
    tuple[np.ndarray, np.ndarray] | None
)  # the other jobs' part of the objective, as `Objective.others` gives it


class Objective(Protocol):
    """The search's objective, split so that one job's moves are valued against the other jobs' fixed part.

    An objective must be non-decreasing in every job's per-profile regret, and read a call only through its RANK lowest draws;
    the candidates' dominance pruning relies on it; see docs/notes/candidate_dominance.md."""

    def others(self, atoms: list[Atom]) -> OthersCurve: ...

    def value(
        self, curve: OthersCurve, R: np.ndarray, w: np.ndarray
    ) -> np.ndarray: ...  # per row of R (rows, L)


class ExpectedMax(Objective):
    """V-hat (eq. plan-value): the mean of the largest regret over independent jobs. For one job, with M the largest regret of the
    others, H(x) = E[max(M, x)] is piecewise linear between M's values, and V-hat = sum_l w_l H(r_l).
    """

    def others(self, atoms: list[Atom]) -> OthersCurve:
        """(x, H(x)) at the values of M = the max of the independent discrete regrets [(values, weights), ...]; None if none."""
        if not atoms:
            return None
        z = np.unique(np.concatenate([v for v, _ in atoms]))
        G = np.ones(len(z))
        for v, w in atoms:
            o = np.argsort(v)
            G *= np.concatenate([[0.0], np.cumsum(w[o])])[
                np.searchsorted(v[o], z, side="right")
            ]
        tail = np.concatenate(
            [np.cumsum((np.diff(z) * (1.0 - G[:-1]))[::-1])[::-1], [0.0]]
        )
        return z, z + tail

    def value(self, curve: OthersCurve, R: np.ndarray, w: np.ndarray) -> np.ndarray:
        """E[max(M, r)] for every row r of the regrets R (rows, L) of one job with weights w."""
        if curve is None:
            return R @ w
        z, H = curve
        return np.where(R > z[-1], R, np.interp(R, z, H)) @ w


def job_state(
    batch: Batch, j: int, profiles: PossibleProfiles, reference: ReferenceRule = all_pairs
) -> JobState:
    """The state of job j with no calls chosen. The candidates (paper, "The candidates"): on every admissible pair whose planned
    set-up fits B', the lengths of `lengths` up to n_cap = the longest call that fits B' (at most the longest possible profile's
    end), without the calls a shorter candidate of the pair dominates. The references: per possible profile its best value of one
    call within B' over the pairs the reference rule keeps (`all_pairs`, as run: every admissible pair, those whose set-up does
    not fit at n_cap = 0; `pairs_that_fit`: only those whose planned set-up fits B'); if the rule keeps none, the value without a
    call (as water-filling's idle job).
    """
    Bp = batch.planning_ms
    calls, t, device, draws = [], [], [], []
    best = np.full(len(profiles.weights), np.inf)
    ruled = False
    for d, configuration in batch.pairs():
        conf = batch.configurations[configuration]
        setup_ms, iteration_ms = batch.setup_ms(j, configuration), batch.iteration_ms(
            j, configuration
        )
        n_cap = max(0, min(longest_call(Bp, setup_ms, iteration_ms), profiles.end(conf)))
        if reference(batch, j, configuration):
            best = np.minimum(best, profiles.best_single(conf, n_cap))
            ruled = True
        if setup_ms > Bp + TIME_TOL:
            continue
        Ns = lengths(n_cap)
        T = profiles.lowest(conf, Ns)
        # dominance pruning: safe only for objectives meeting the condition of `Objective` (docs/notes/candidate_dominance.md)
        dominates = np.all(
            T[:, :, None, :] <= T[:, None, :, :] + DOMINANCE_TOL, axis=(0, 3)
        ).tolist()
        kept = []
        for q in range(len(Ns)):
            if not any(dominates[p][q] for p in kept):
                kept.append(q)
                calls.append(Call(d, conf, int(Ns[q])))
                t.append(setup_ms + iteration_ms * int(Ns[q]))
                device.append(d)
                draws.append(T[:, q])
    L = len(profiles.weights)
    if not ruled:
        best = np.full(L, float(batch.zero_values[j]))
    draws = np.stack(draws).transpose(1, 0, 2) if draws else np.zeros((L, 0, RANK))
    return JobState(
        calls,
        np.asarray(t, float),
        np.asarray(device, int),
        draws,
        np.asarray(profiles.weights, float),
        best,
        float(batch.zero_values[j]),
    )


def device_loads(
    states: list[JobState], D: int, chosen: Sequence[list[int]] | None = None
) -> np.ndarray:
    """Per device the planned time of the chosen calls (default: each state's S), summed job by job in the order the calls were
    taken."""
    S_all = [x.S for x in states] if chosen is None else chosen
    return sum(
        (
            np.bincount(x.device[S], x.t[S], D) if S else np.zeros(D)
            for x, S in zip(states, S_all)
        ),
        np.zeros(D),
    )


def repair(states: list[JobState], start: Plan, batch: Batch) -> list[list[int]]:
    """Repair: each call of the initial plan becomes the longest candidate of its pair with at most its N and at most its
    planned time, scaled down by B' / the device's load where the plan overfills a device (no such candidate: the call is
    dropped); then each job without a call, hardest first (the largest smallest expected regret of a single call), gets the
    candidate of least expected regret that fits its device's free time, ties to the shorter. Returns per job the chosen
    candidates in the order taken; the states are not changed.
    """
    Bp, D = batch.planning_ms, len(batch.devices)
    load = np.zeros(D)
    planned: dict[int, list[tuple[Call, float]]] = {}
    for j, job in enumerate(batch.jobs):
        for call in calls(start, job):
            t = batch.planned_ms(j, call)
            planned.setdefault(j, []).append((call, t))
            load[call.device] += t
    chosen: list[list[int]] = []
    for j, x in enumerate(states):
        S = []
        for call, t in planned.get(j, []):
            f = min(1.0, Bp / load[call.device]) if load[call.device] > 0 else 1.0
            under = [
                a
                for a, y in enumerate(x.calls)
                if y.device == call.device
                and y.configuration == call.configuration
                and y.N <= call.N
                and x.t[a] <= f * t + TIME_TOL
            ]
            if under:
                S.append(max(under, key=lambda a: x.calls[a].N))
        chosen.append(S)
    single = [
        (
            ((x.draws[:, :, -1] - x.reference[:, None]).T @ x.weights)
            if len(x.t)
            else np.empty(0)
        )
        for x in states
    ]
    for q in np.argsort([e.min() if len(e) else -np.inf for e in single])[::-1]:
        x = states[q]
        if not chosen[q] and len(x.t):
            c = np.flatnonzero(
                x.t <= Bp - device_loads(states, D, chosen)[x.device] + TIME_TOL
            )
            if len(c):
                chosen[q] = [int(c[np.lexsort((x.t[c], single[q][c]))[0]])]
    return chosen


def exchange_idle(
    states: list[JobState],
    E: list[np.ndarray],
    current: float,
    free: np.ndarray,
    min_gain: float,
) -> tuple[int, int] | None:
    """ExchangeIdle: the move of one job paid by idle time (it needs at most its device's free time) that lowers V-hat most and by
    more than min_gain; ties to the smaller change of time, then the lower job. Returns (job, move) or None.
    """
    best = None
    for q, x in enumerate(states):
        if not len(x.t):
            continue
        m = x.moves()
        ok = np.flatnonzero(
            (E[q] < current - min_gain)
            & (m.new >= 0)
            & (m.need <= free[m.dev] + TIME_TOL)
        )
        if len(ok):
            i = ok[np.lexsort((m.dt[ok], E[q][ok]))[0]]
            if best is None or (E[q][i], m.dt[i]) < best[:2]:
                best = (E[q][i], m.dt[i], q, i)
    return None if best is None else (best[2], int(best[3]))


def exchange_jobs(
    states: list[JobState],
    E: list[np.ndarray],
    current: float,
    free: np.ndarray,
    min_gain: float,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """ExchangeJobs: a job taking more time on one device (a taker, whose move alone lowers V-hat) and another job giving time
    there (a giver), the pair with the smallest sum of their two V-hat values alone among the pairs whose times fit together.
    Returns ((taker, move), (giver, move)) or None; the caller keeps it only if the two together lower V-hat (only the best pair is
    tried, kept as stored)."""
    best, pair, part = np.inf, None, []
    for q, x in enumerate(states):
        if not len(x.t):
            part.append(([], []))
            continue
        m = x.moves()
        take = np.flatnonzero(m.one & (m.dt > TIME_TOL) & (E[q] < current - min_gain))
        give = np.flatnonzero(m.one & (m.dt < -TIME_TOL))
        part.append((take, give))
    for d in range(len(free)):
        givers = []
        for p, x in enumerate(states):
            g = part[p][1]
            g = g[x.moves().dev[g] == d] if len(g) else g
            if len(
                g
            ):  # by freed time, the least V-hat among the moves that free at least as much
                o = g[np.argsort(-x.moves().dt[g])]
                e = E[p][o]
                k = len(o) - 1 - np.arange(len(o))
                run = np.minimum.accumulate(e[::-1])
                at = np.maximum.accumulate(
                    np.where(e[::-1] <= run, np.arange(len(o)), 0)
                )
                givers.append((p, -x.moves().dt[o], run[::-1], o[k[at]][::-1]))
        for q, x in enumerate(states):
            t = part[q][0]
            t = t[x.moves().dev[t] == d] if len(t) else t
            if not len(t):
                continue
            for p, freed, loss, idx in givers:
                if p == q:
                    continue
                at = np.searchsorted(freed, x.moves().dt[t] - free[d] - TIME_TOL)
                ok = at < len(freed)
                if ok.any():
                    s = E[q][t[ok]] + loss[at[ok]]
                    i = int(np.argmin(s))
                    if s[i] < best:
                        best, pair = s[i], (
                            (q, int(t[ok][i])),
                            (p, int(idx[at[ok][i]])),
                        )
    return pair


def search(
    states: list[JobState],
    batch: Batch,
    objective: Objective,
    transfer: bool,
    min_gain: float = MIN_GAIN,
    max_moves: int = MAX_MOVES,
) -> tuple[float, dict[str, int]]:
    """Lines 2-9 of Algorithm 1 on the repaired plan (in place). Returns (V-hat of the plan, counts of the exchanges)."""
    Bp, D = batch.planning_ms, len(batch.devices)
    count = dict(moves=0, transfers=0)
    while sum(count.values()) < max_moves:
        free = Bp - device_loads(states, D)
        atoms = [(x.regret, x.weights) for x in states]
        others = [
            objective.others(atoms[:q] + atoms[q + 1 :]) for q in range(len(states))
        ]
        current = float(
            objective.value(others[0], states[0].regret[None], states[0].weights)[0]
        )
        E = [
            (
                objective.value(others[q], x.moves().R, x.weights)
                if len(x.t)
                else np.empty(0)
            )
            for q, x in enumerate(states)
        ]
        move = exchange_idle(states, E, current, free, min_gain)
        if move is not None:
            states[move[0]].apply(move[1])
            count["moves"] += 1
            continue
        pair = exchange_jobs(states, E, current, free, min_gain) if transfer else None
        if pair is None:
            return current, count
        (q, i), (p, k) = pair
        rest = [a for y, a in enumerate(atoms) if y != q and y != p] + [
            (states[p].moves().R[k], states[p].weights)
        ]
        if (
            objective.value(
                objective.others(rest), states[q].moves().R[i][None], states[q].weights
            )[0]
            >= current - min_gain
        ):
            return current, count
        states[q].apply(i)
        states[p].apply(k)
        count["transfers"] += 1
    return (
        float(
            objective.value(
                objective.others([(x.regret, x.weights) for x in states[1:]]),
                states[0].regret[None],
                states[0].weights,
            )[0]
        ),
        count,
    )


class LocalSearch(Planner):
    """Algorithm 1: from the plan of `start` (default, as run: water-filling under all_pairs with each device lowered to its own
    level, before the spare time is shared, at the same B'), Repair, then exchanges with idle time, else (transfer=True)
    between two jobs, until none lowers V-hat by more than 1e-6. `reference`: the rule of the candidates' references
    (`all_pairs`, as run, the default; `pairs_that_fit`, as the paper). transfer=False is the variant without ExchangeJobs (cp_E
    of the run), kept for the selection table. `max_moves`: the search's limit of exchanges (0: Repair only, the
    first pass of `starts`). Planned: V-hat, each job's expected regret, and counts: moves, transfers, and
    `order`, each job's calls in the order the search took them.
    """

    name = "local_search"

    def __init__(
        self,
        start: Planner = WaterFilling(all_pairs, (lower_each_device,)),
        objective: Objective = ExpectedMax(),
        transfer: bool = True,
        reference: ReferenceRule = all_pairs,
        max_moves: int = MAX_MOVES,
    ) -> None:
        self.start = start
        self.objective = objective
        self.transfer = transfer
        self.reference = reference
        self.max_moves = max_moves

    def plan(self, batch: Batch, prediction: Prediction) -> Planned:
        start = self.start.plan(batch, prediction).plan
        states = [
            job_state(batch, j, prediction.possible_profiles(job), self.reference)
            for j, job in enumerate(batch.jobs)
        ]
        for x, S in zip(states, repair(states, start, batch)):
            x.set(S)
        value, count = search(states, batch, self.objective, self.transfer, max_moves=self.max_moves)
        expected = {
            job: float(x.regret @ x.weights) for job, x in zip(batch.jobs, states)
        }
        chosen = {job: [x.calls[a] for a in x.S] for job, x in zip(batch.jobs, states)}
        return Planned(
            plan_of(chosen), float(value), expected, dict(count, order=chosen)
        )
