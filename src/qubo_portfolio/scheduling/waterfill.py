"""Water-filling (paper, Algorithm 2 `alg:wf`; App. A "The one-call problem and water-filling"), as a level search followed by
refinements (design note 10).

The level search (`level_search`, Algorithm 2 lines 1-6): one call per job, the lowest common level of predicted regret that
every job can reach, found by bisection over the levels at which a need changes (SortedLevels, Needs, Place); while no level is
feasible, a job is left without a call and the search repeats (App. A). It returns a `WaterLevel`: the plan at the common level
z_lo and what the search fixed. The reference rule is its argument, since it changes the problem: `all_pairs` (as run, the
default: a pair whose planned set-up does not fit B' counts at N = 0) or `pairs_that_fit` (as the paper: only the pairs whose
planned set-up fits B').

Refinements take a plan and return a plan, the level search's result passed alongside read-only; `WaterFilling(refine=...)`
applies them in order. The rules: `lower_each_device` (each device its own lowest level: the run, DEPARTURES C3),
`share_as_run` (ShareSpareTime as the run did it, C1 / C2), `share_with_margins` (C1 corrected) and `share_as_written` (the
paper's sentence). The default, `WaterFilling()` = (all_pairs, (lower_each_device, share_as_run)), is the deployed water-filling
and reproduces the paper's results; `refine=()` is Place(Needs(z_lo)) alone. The named variants and their comparisons (design
note 12) are the study's, in experiments/planner_variants/variants.py.

The predicted values are the prediction's q-hat (`PredictedValue`: the weighted mean over the possible profiles), rounded to 10
decimals by the prediction. The reference b_j of a job is its best predicted value of one call within B' over the pairs the rule
keeps. A job none of whose pairs has a planned set-up within B' is idle: it gets no call and its regret is 0 at every level.
"""
from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np

from .problem import LOAD_TOL, Batch, Call, Plan, Planned, Planner, Prediction, calls, plan_of
from .shared import longest_call

LEVEL_TOL = 1e-12   # a need meets a level up to this

ReferenceRule = Callable[[Batch, int, int], bool]   # (batch, job j, configuration c): does the pair take part in job j's problem


def all_pairs(batch: Batch, j: int, c: int) -> bool:
    """As run: every admissible pair takes part; one whose planned set-up exceeds B' only at N = 0 (its value there enters the
    reference and the levels; its call never fits, so Place never uses it)."""
    return True


def pairs_that_fit(batch: Batch, j: int, c: int) -> bool:
    """As the paper: only a pair whose planned set-up fits B' (up to LOAD_TOL, the rule of the idle jobs) takes part."""
    return bool(batch.setup_ms(j, c) <= batch.planning_ms + LOAD_TOL)


@dataclass(frozen=True)
class OneCallProblem:
    """The one-call problem of a batch (eq. one-call) after the reference rule. Pairs are `Batch.pairs()`, by position."""
    running_min: list[list[np.ndarray]]   # [job][pair] the running minima of the predicted values, N = 0 .. the longest call
                                          # whose planned time fits B' (empty: a pair the rule leaves out); an idle job: [v_j]
    idle: np.ndarray                      # (jobs,) bool
    reference: np.ndarray                 # (jobs,) b_j: the best predicted value of one call within B' over the pairs kept
    levels: np.ndarray                    # SortedLevels
    pair: tuple[int, ...] | None = None   # each job's fixed pair (a pair rule); the other pairs' minima are then empty


PairRule = Callable[[OneCallProblem, Batch], Sequence[int]]   # each job's pair (position in Batch.pairs()), fixed before the search


@dataclass(frozen=True)
class WaterLevel:
    """The level search's result; no refinement changes it."""
    plan: Plan                  # the calls at the common level (the first refinement's input); an idle job has none
    device: dict[str, int]      # each job's device under Place, idle jobs included (they have no call but keep a device)
    idle: frozenset[str]        # jobs without a call at the common level
    value: float                # the largest predicted regret of the plan at the common level (z_lo up to the last bits)
    problem: OneCallProblem
    index: int                  # the position of the common level in problem.levels


Refinement = Callable[[Plan, WaterLevel, Batch, Prediction], Plan]   # one call per job in, one call (or none) per job out


def running_minima(batch: Batch, prediction: Prediction, reference: ReferenceRule) -> list[list[np.ndarray]]:
    """Per job and pair the running minima of the predicted values up to the longest call whose planned time fits B'
    (`longest_call`: floor(max((B' - planned set-up) / planned time per iteration, 0))); empty for a pair the reference rule
    leaves out."""
    Bp, out = batch.planning_ms, []
    for j, job in enumerate(batch.jobs):
        row = []
        for d, c in batch.pairs():
            if not reference(batch, j, c):
                row.append(np.empty(0))
                continue
            n = longest_call(Bp, batch.setup_ms(j, c), batch.iteration_ms(j, c))
            row.append(np.minimum.accumulate(np.asarray(prediction.value(job, batch.configurations[c]).values(n), float)))
        out.append(row)
    return out


def sorted_levels(running_min: list[list[np.ndarray]], b: np.ndarray) -> np.ndarray:
    """SortedLevels: the regrets z = q-hat - b_j at which some need changes, i.e. at the new running minima of the predicted
    values, ascending and distinct."""
    vals = []
    for j, row in enumerate(running_min):
        for m in row:
            step = np.ones(len(m), bool)
            step[1:] = m[1:] < m[:-1]
            vals.append(m[step] - b[j])
    return np.unique(np.concatenate(vals))


def one_call_problem(running_min: list[list[np.ndarray]], idle: np.ndarray) -> OneCallProblem:
    """The problem as it stands: its references (over the pairs kept) and levels."""
    b = np.array([min(m[-1] for m in row if len(m)) for row in running_min])
    return OneCallProblem(running_min, idle.copy(), b, sorted_levels(running_min, b))


def fix_pairs(prob: OneCallProblem, pair: Sequence[int]) -> OneCallProblem:
    """The problem with job j on pair[j] only (design note 18): the references stay those over every pair."""
    kept = [[m if p == pair[j] else np.empty(0) for p, m in enumerate(row)] for j, row in enumerate(prob.running_min)]
    return replace(prob, running_min=kept, levels=sorted_levels(kept, prob.reference), pair=tuple(int(p) for p in pair))


def needs(prob: OneCallProblem, batch: Batch, z: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Needs: per job and device the least planned time of a call on that device whose predicted regret is at most z (the first
    such N on each pair; the first pair on ties), with its pair (position in `Batch.pairs()`) and N; inf where none. Idle jobs
    need no time."""
    pairs = batch.pairs()
    K, D = len(batch.jobs), len(batch.devices)
    setup, iteration = batch.F_hat * batch.margins[:, 0], batch.s_hat * batch.margins[:, 1]   # Batch.setup_ms, iteration_ms
    time, pair, N = np.full((K, D), np.inf), np.zeros((K, D), int), np.zeros((K, D), int)
    for j in range(K):
        level = prob.reference[j] + z + LEVEL_TOL
        for p, (d, c) in enumerate(pairs):
            m = prob.running_min[j][p]
            n = int(np.searchsorted(-m, -level, side="left"))
            if n == len(m):
                continue
            t = 0.0 if (n == 0 and prob.idle[j]) else setup[j, c] + iteration[j, c] * n
            if t < time[j, d]:
                time[j, d], pair[j, d], N[j, d] = t, p, n
    return time, pair, N


def device_maps(K: int, D: int) -> np.ndarray:
    """Every map of jobs to devices, (D^K, K), in itertools.product order."""
    return np.array(list(itertools.product(range(D), repeat=K)), np.int64).reshape(-1, K)


def loads(time: np.ndarray, maps: np.ndarray) -> np.ndarray:
    """(maps, devices): each device's planned load under each map, summed from the last job to the first."""
    K, D = time.shape
    L = np.zeros((len(maps), D))
    for j in reversed(range(K)):
        L = L + np.where(maps[:, j, None] == np.arange(D)[None, :], time[j][None, :], 0.0)
    return L


def place(time: np.ndarray, maps: np.ndarray, Bp: float) -> int | None:
    """Place: the first map, in product order, under which every device's load fits B'; None if none does."""
    ok = np.flatnonzero((loads(time, maps) <= Bp + LOAD_TOL).all(axis=1))
    return int(ok[0]) if len(ok) else None


def lowest(feasible: Callable[[int], bool], lo: int, hi: int) -> int | None:
    """The smallest i in [lo, hi] with feasible(i), by bisection (feasibility is monotone in the level); None if none."""
    if hi < lo or not feasible(hi):
        return None
    while lo < hi:
        i = (lo + hi) // 2
        if feasible(i):
            hi = i
        else:
            lo = i + 1
    return lo


def common_level(prob: OneCallProblem, batch: Batch) -> tuple[int, np.ndarray] | None:
    """Lines 1-6 of Algorithm 2: the lowest level z_lo at which Place(Needs(z)) finds a map, by bisection over SortedLevels, and
    that map; None if no level is feasible (with every job idle: the first level and the first map)."""
    z, Bp = prob.levels, batch.planning_ms
    maps = device_maps(len(batch.jobs), len(batch.devices))
    top = lowest(lambda i: place(needs(prob, batch, z[i])[0], maps, Bp) is not None, 0, len(z) - 1)
    if top is None:
        return (0, maps[0]) if prob.idle.all() else None
    m = place(needs(prob, batch, z[top])[0], maps, Bp)
    assert m is not None
    return top, maps[m]


def calls_of(batch: Batch, prob: OneCallProblem, pair: np.ndarray, N: np.ndarray, jobs: Sequence[int],
             device: Callable[[int], int]) -> dict[str, tuple[Call, ...]]:
    """Each of `jobs` the call that Needs (pair, N) gives it on its device `device(j)`; an idle job none."""
    pairs = batch.pairs()
    return {batch.jobs[j]: () if prob.idle[j] else
            (Call(device(j), batch.configurations[pairs[pair[j, device(j)]][1]], int(N[j, device(j)])),) for j in jobs}


def loads_fit(batch: Batch, plan: Plan) -> bool:
    """The re-check of the loads: each device's planned load, summed job by job, finite and within max(B', 0) (kept as stored;
    Place's test already holds, summed in the other order)."""
    load = np.zeros(len(batch.devices))
    for j, job in enumerate(batch.jobs):
        for call in calls(plan, job):
            load[call.device] += batch.planned_ms(j, call)
    return bool(np.all(np.isfinite(load)) and np.all(load <= max(batch.planning_ms, 0.0) + LOAD_TOL))


def leave_without_call(running_min: list[list[np.ndarray]], idle: np.ndarray, j: int, zero_value: float) -> None:
    """Job j becomes idle: on every pair its only value is v_j, the value without a call."""
    idle[j] = True
    running_min[j] = [np.array([zero_value], float) for _ in running_min[j]]


def level_search(batch: Batch, prediction: Prediction, reference: ReferenceRule = all_pairs, pairs: PairRule | None = None) -> WaterLevel:
    """Algorithm 2 lines 1-6 and App. A's idle jobs: a job whose planned set-up exceeds B' on every pair is idle from the start;
    while no level is feasible (or the plan found fails the re-check of the loads), the job with the longest smallest planned
    set-up becomes idle and the search repeats. With `pairs` each job is limited to the pair the rule gives it, chosen again in
    every round (design note 18)."""
    running_min = running_minima(batch, prediction, reference)
    admissible, Bp = batch.pairs(), batch.planning_ms
    setup = np.array([[batch.setup_ms(j, c) for _, c in admissible] for j in range(len(batch.jobs))]).reshape(len(batch.jobs), len(admissible))
    idle = np.zeros(len(batch.jobs), bool)
    for j in np.flatnonzero((setup > Bp + LOAD_TOL).all(axis=1)):
        leave_without_call(running_min, idle, int(j), float(batch.zero_values[j]))
    while True:
        prob = one_call_problem(running_min, idle)
        if pairs is not None:
            prob = fix_pairs(prob, pairs(prob, batch))
        found = common_level(prob, batch)
        if found is not None:
            top, m = found
            _, pair, N = needs(prob, batch, prob.levels[top])
            plan = calls_of(batch, prob, pair, N, range(len(batch.jobs)), lambda j: int(m[j]))
            if loads_fit(batch, plan):
                value = max(prob.running_min[j][pair[j, m[j]]][N[j, m[j]]] - prob.reference[j] for j in range(len(batch.jobs)))
                return WaterLevel(plan, {job: int(m[j]) for j, job in enumerate(batch.jobs)},
                                  frozenset(job for j, job in enumerate(batch.jobs) if prob.idle[j]), float(value), prob, top)
        if idle.all():
            raise RuntimeError("water-filling: infeasible with every job idle")
        j = int(np.argmax(np.where(idle, -np.inf, setup.min(axis=1))))
        leave_without_call(running_min, idle, j, float(batch.zero_values[j]))


def job_regret(level: WaterLevel, batch: Batch, prediction: Prediction, j: int, job_calls: tuple[Call, ...]) -> float:
    """The predicted regret of job j with its one call (q-hat at N - b_j) or without one (v_j - b_j)."""
    b = level.problem.reference[j]
    if not job_calls:
        return float(batch.zero_values[j] - b)
    (call,) = job_calls
    return float(prediction.value(batch.jobs[j], call.configuration).values(call.N)[-1] - b)


def lower_each_device(plan: Plan, level: WaterLevel, batch: Batch, prediction: Prediction) -> Plan:
    """Each device takes its own lowest level: the lowest level, up to the common one, at which Needs of the jobs Place gave it
    fit B' on it; its jobs take those calls (an idle job none) where this lowers the device's largest predicted regret in the
    plan. As run (PAPER_VS_CODE W5, DEPARTURES C3): on the plan at the common level a device with slack gives it to its jobs as
    longer calls (there the condition only skips devices whose calls would not change); the batch value is unchanged. Loads
    within B' stay within B'."""
    prob, Bp = level.problem, batch.planning_ms
    out = dict(plan)
    for d in sorted(set(level.device.values())):
        mine = np.array([j for j, job in enumerate(batch.jobs) if level.device[job] == d])

        def fits(i: int, mine: np.ndarray = mine, d: int = d) -> bool:
            return bool(sum(needs(prob, batch, prob.levels[i])[0][mine[::-1], d], 0.0) <= Bp + LOAD_TOL)

        i = lowest(fits, 0, level.index)
        if i is None:
            continue
        _, pair, N = needs(prob, batch, prob.levels[i])
        lowered = calls_of(batch, prob, pair, N, mine.tolist(), lambda j, d=d: d)
        before = max(job_regret(level, batch, prediction, j, calls(plan, batch.jobs[j])) for j in mine)
        after = max(job_regret(level, batch, prediction, j, lowered[batch.jobs[j]]) for j in mine)
        if after < before:
            out.update(lowered)
    return out


def share_as_run(plan: Plan, level: WaterLevel, batch: Batch, prediction: Prediction) -> Plan:
    """ShareSpareTime as the paper's run did it (author, 18 Dec: kept for the reproduction; 21 Dec: **sizing at the point
    estimates without margins is a bug** (DEPARTURES C1), kept for the reproduction; `share_with_margins` is the same step with
    the bug corrected, `share_as_written` the paper's sentence). See `_share` for the step; here it sizes calls with F-hat and
    s-hat. A device's planned load (with margins) can exceed B'; an idle job gets a call."""
    return _share(plan, level, batch, prediction, batch.F_hat, batch.s_hat)


def share_with_margins(plan: Plan, level: WaterLevel, batch: Batch, prediction: Prediction) -> Plan:
    """`share_as_run` with C1 corrected (design note 12, WF2): the same step, sizing every call with the planned times
    F-hat (1 + delta_F) and s-hat (1 + delta_s), as the level search and the launch do. Everything else is as run
    (configuration reselection, first on ties, capped jobs giving time back, idle jobs getting a call)."""
    return _share(plan, level, batch, prediction, batch.F_hat * batch.margins[:, 0], batch.s_hat * batch.margins[:, 1])


def _share(plan: Plan, level: WaterLevel, batch: Batch, prediction: Prediction, F: np.ndarray, s: np.ndarray) -> Plan:
    """The run's ShareSpareTime with set-up F and per-iteration time s (jobs, configurations). Job j on device d (Place's
    device, idle jobs included) gets B_j = the planned time of its call (0 without one) + (B' - the device's planned load) /
    the device's number of jobs, and runs, among the device's configurations whose set-up F fits B_j (all of them if none does:
    the boundary case of design note 12, WF2), the one with the best predicted value at the best N with F + N s <= B_j, N at
    most the value's end; first configuration on ties; a job with a fixed pair and a call keeps its configuration. A job capped at its value's end keeps only the time its call needs
    (F + N s, rounded up until it affords N), and the freed time is shared again among the device's other jobs. The initial
    loads and shares use the planned times (`Batch.planned_ms`) in every variant."""
    Bp, D, prob = batch.planning_ms, len(batch.devices), level.problem
    kept = {} if prob.pair is None else {j: batch.pairs()[p][1] for j, p in enumerate(prob.pair) if not prob.idle[j]}
    device = {j: level.device[job] for j, job in enumerate(batch.jobs)}
    planned = {j: sum((batch.planned_ms(j, c) for c in calls(plan, job)), 0.0) for j, job in enumerate(batch.jobs)}
    load, count = np.zeros(D), np.zeros(D)
    for j in device:
        load[device[j]] += planned[j]
        count[device[j]] += 1
    q = lambda j, c: prediction.value(batch.jobs[j], batch.configurations[c])  # noqa: E731

    def fit(j: int, c: int, share: float) -> int:
        return longest_call(share, F[j, c], s[j, c])

    def choose(j: int, d: int, share: float) -> tuple[float, int, int]:
        every = [kept[j]] if j in kept else list(np.flatnonzero(batch.accepts[:, d]))
        on = [c for c in every if F[j, c] <= share + LOAD_TOL] or every
        best = None
        for c in on:
            v, n = q(j, c).best(min(fit(j, c, share), int(q(j, c).end)))
            if best is None or v < best[0]:
                best = (v, int(c), n)
        assert best is not None
        return best
    share = {j: planned[j] + (Bp - load[device[j]]) / count[device[j]] for j in device}
    best = {j: choose(j, device[j], share[j]) for j in share}
    for d in sorted(set(device.values())):
        mine, capped = [j for j in share if device[j] == d], set()
        while True:
            free = 0.0
            for j in mine:
                if j in capped:
                    continue
                _, c, n = best[j]
                if n >= 1 and n == int(q(j, c).end) and fit(j, c, share[j]) > n:
                    used = F[j, c] + s[j, c] * n
                    while fit(j, c, used) < n:
                        used = np.nextafter(used, np.inf)
                    free += share[j] - used
                    share[j] = used
                    capped.add(j)
            rest = [j for j in mine if j not in capped]
            if free <= 0 or not rest:
                break
            for j in rest:
                share[j] += free / len(rest)
                best[j] = choose(j, d, share[j])
    return plan_of({batch.jobs[j]: [Call(device[j], batch.configurations[best[j][1]], int(best[j][2]))] for j in share})


def share_as_written(plan: Plan, level: WaterLevel, batch: Batch, prediction: Prediction) -> Plan:
    """ShareSpareTime as the paper writes it (Sec. 4.4): each device's spare time B' - load is shared evenly among its jobs that
    have a call; each keeps its pair and runs the N with the best predicted value whose planned time (with margins) fits its share
    (never fewer iterations than it had), at most the value's end, ties to the larger N. A job without a call stays without one.
    Meant with `level_search(reference=pairs_that_fit)` (`refine=(share_as_written,)`). Loads within B' stay within B'."""
    Bp, D = batch.planning_ms, len(batch.devices)
    load, count = np.zeros(D), np.zeros(D)
    for j, job in enumerate(batch.jobs):
        for call in calls(plan, job):
            load[call.device] += batch.planned_ms(j, call)
            count[call.device] += 1
    chosen: dict[str, list[Call]] = {}
    for j, job in enumerate(batch.jobs):
        chosen[job] = []
        for call in calls(plan, job):
            d, c = call.device, batch.index[call.configuration]
            share = batch.planned_ms(j, call) + (Bp - load[d]) / count[d]
            n = max(longest_call(share, batch.setup_ms(j, c), batch.iteration_ms(j, c)), call.N)
            q = prediction.value(job, call.configuration)
            _, N = q.best(min(n, int(q.end)))
            chosen[job].append(Call(d, call.configuration, int(N)))
    return plan_of(chosen)


class WaterFilling(Planner):
    """Algorithm 2: the level search under `reference`, then the refinements `refine` in order. The default
    (all_pairs; lower_each_device, share_as_run) is the deployed water-filling and reproduces the paper's results;
    `share_as_written` is meant with `reference=pairs_that_fit`. `pairs`: a rule that fixes each job's pair first
    (`baselines/pairs_first.py`; default: the search chooses them). Planned: the plan, the water level z_lo, each job's predicted
    regret under the plan returned."""
    name = "water_filling"

    def __init__(
        self,
        reference: ReferenceRule = all_pairs,
        refine: Sequence[Refinement] = (lower_each_device, share_as_run),
        pairs: PairRule | None = None,
    ) -> None:
        self.reference = reference
        self.refine = tuple(refine)
        self.pairs = pairs

    def plan(self, batch: Batch, prediction: Prediction) -> Planned:
        level = level_search(batch, prediction, self.reference, self.pairs)
        plan = level.plan
        for rule in self.refine:
            plan = rule(plan, level, batch, prediction)
        regret = {job: job_regret(level, batch, prediction, j, calls(plan, job)) for j, job in enumerate(batch.jobs)}
        return Planned(plan, level.value, regret)
