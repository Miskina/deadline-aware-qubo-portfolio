"""Water-filling (paper, Algorithm 2 `alg:wf`; App. A "The one-call problem and water-filling"): one call per job, the lowest
common level of predicted regret that every job can reach, found by bisection over the levels at which a need changes; then
each device's spare time is shared among its jobs.

The predicted values are the prediction's curves (the weighted mean over the possible profiles), rounded to 10 decimals by the
prediction. The reference of a job is its best predicted value of one call within B'. A job none of whose calls has a planned
set-up within B' is idle: it gets no call and its regret is 0 at every level.
"""
import itertools
from dataclasses import dataclass

import numpy as np

from .problem import LOAD_TOL, Call, PlanInfo, plan_of

LEVEL_TOL = 1e-12   # a need meets a level up to this


@dataclass
class OneCallProblem:
    """The one-call problem of a batch: per job and admissible pair (device-major) the planned set-up and per-iteration ms and the
    running minimum of the predicted values over the counts whose planned time fits B'; the references; the idle jobs."""
    pairs: list
    setup: np.ndarray        # (jobs, pairs)
    iteration: np.ndarray    # (jobs, pairs)
    best_so_far: list        # [job][pair] running minima of the predicted values, N = 0 .. the longest call that fits B'
    idle: np.ndarray         # (jobs,) bool
    zero_values: np.ndarray

    def reference(self):
        """b_j: the job's best predicted value of one call within B' over all its pairs (pairs whose set-up does not fit B'
        included, at N = 0: kept as stored)."""
        return np.array([min(m[-1] for m in row) for row in self.best_so_far])

    def make_idle(self, j):
        self.idle[j] = True
        self.best_so_far[j] = [np.array([self.zero_values[j]], float) for _ in self.pairs]


def one_call_problem(batch, prediction):
    """The inputs of eq. (one-call): for every job and pair the predicted values up to floor(max((B' - planned set-up) / planned
    time per iteration, 0)) iterations, as running minima; a job whose planned set-up exceeds B' on every pair is idle."""
    pairs, Bp = batch.pairs(), batch.planning_ms
    K = len(batch.jobs)
    setup, iteration = np.zeros((K, len(pairs))), np.zeros((K, len(pairs)))
    best = []
    for j, job in enumerate(batch.jobs):
        row = []
        for p, (d, c) in enumerate(pairs):
            setup[j, p], iteration[j, p] = batch.setup_ms(j, c), batch.iteration_ms(j, c)
            n = int(np.floor(max((Bp - setup[j, p]) / iteration[j, p], 0.0)))
            row.append(np.minimum.accumulate(np.asarray(prediction.curves(job, batch.configurations[c]).head(n), float)))
        best.append(row)
    prob = OneCallProblem(pairs, setup, iteration, best, np.zeros(K, bool), np.asarray(batch.zero_values, float))
    for j in np.flatnonzero((setup > Bp + LOAD_TOL).all(axis=1)):
        prob.make_idle(int(j))
    return prob


def sorted_levels(prob, b):
    """SortedLevels: the regrets z = q-hat - b_j at which some need changes, i.e. at the new running minima of the predicted
    values, ascending and distinct."""
    vals = []
    for j, row in enumerate(prob.best_so_far):
        for m in row:
            step = np.ones(len(m), bool)
            step[1:] = m[1:] < m[:-1]
            vals.append(m[step] - b[j])
    return np.unique(np.concatenate(vals))


def needs(prob, b, z, devices):
    """Needs: per job and device the least planned time of a call on that device whose predicted regret is at most z (the
    first such N on each pair; the first pair on ties), with its pair and N; inf where none. Idle jobs need no time."""
    K = len(prob.best_so_far)
    time, pair, N = np.full((K, devices), np.inf), np.zeros((K, devices), int), np.zeros((K, devices), int)
    for j in range(K):
        level = b[j] + z + LEVEL_TOL
        for p, (d, c) in enumerate(prob.pairs):
            m = prob.best_so_far[j][p]
            n = int(np.searchsorted(-m, -level, side="left"))
            if n == len(m):
                continue
            t = 0.0 if (n == 0 and prob.idle[j]) else prob.setup[j, p] + prob.iteration[j, p] * n
            if t < time[j, d]:
                time[j, d], pair[j, d], N[j, d] = t, p, n
    return time, pair, N


def device_maps(K, D):
    """Every map of jobs to devices, (D^K, K), in itertools.product order."""
    return np.array(list(itertools.product(range(D), repeat=K)), np.int64).reshape(-1, K)


def loads(time, maps):
    """(maps, devices): each device's planned load under each map, summed from the last job to the first."""
    K, D = time.shape
    L = np.zeros((len(maps), D))
    for j in reversed(range(K)):
        L = L + np.where(maps[:, j, None] == np.arange(D)[None, :], time[j][None, :], 0.0)
    return L


def place(time, maps, Bp):
    """Place: the first map, in product order, under which every device's load fits B'; None if none does."""
    ok = np.flatnonzero((loads(time, maps) <= Bp + LOAD_TOL).all(axis=1))
    return int(ok[0]) if len(ok) else None


def lowest(feasible, lo, hi):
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


def solve_levels(prob, b, Bp, D):
    """Lines 1-7 of Algorithm 2 and Place at the level found: rows (job, device, pair, N, planned ms), or None if no level is
    feasible. Each used device then takes its own lowest level at which its jobs fit (kept as stored: the jobs of a device with
    slack get longer calls than the common level asks)."""
    z = sorted_levels(prob, b)
    maps = device_maps(len(prob.best_so_far), D)
    top = lowest(lambda i: place(needs(prob, b, z[i], D)[0], maps, Bp) is not None, 0, len(z) - 1)
    if top is None:
        if not prob.idle.all():
            return None
        top, m = 0, maps[0]
    else:
        m = maps[place(needs(prob, b, z[top], D)[0], maps, Bp)]
    rows = []
    for d in sorted(set(m.tolist())):
        mine = np.flatnonzero(m == d)
        fits = lambda i, d=d, mine=mine: bool(sum(needs(prob, b, z[i], D)[0][mine[::-1], d], 0.0) <= Bp + LOAD_TOL)
        level = lowest(fits, 0, top) or 0
        time, pair, N = needs(prob, b, z[level], D)
        rows += [(int(j), d, int(pair[j, d]), int(N[j, d]), float(time[j, d])) for j in mine]
    return sorted(rows)


def solve(batch, prediction):
    """Algorithm 2 without its last step: (rows (job, device, pair, N, planned ms), the one-call problem, the references b, the
    predicted batch value).
    While no level is feasible, the job with the longest planned set-up becomes idle and the search repeats (App. A)."""
    prob = one_call_problem(batch, prediction)
    Bp, D = batch.planning_ms, len(batch.devices)
    while True:
        b = prob.reference()
        rows = solve_levels(prob, b, Bp, D)
        if rows is not None:
            load = np.zeros(D)
            for j, d, p, n, t in rows:
                load[d] += t
            if np.all(np.isfinite(load)) and np.all(load <= max(Bp, 0.0) + LOAD_TOL):
                value = max(prob.best_so_far[j][p][n] - b[j] for j, d, p, n, t in rows)
                return rows, prob, b, value
        if prob.idle.all():
            raise RuntimeError("water-filling: infeasible with every job idle")
        prob.make_idle(int(np.argmax(np.where(prob.idle, -np.inf, prob.setup.min(axis=1)))))


def share_spare_time(rows, batch, prediction):
    """ShareSpareTime, as implemented in the paper's run (author, 18 Dec: kept, not described in the paper): job j on device d
    gets B_j = its planned time + (B' - the device's planned load) / the device's number of jobs, and runs, among the device's
    configurations whose predicted set-up (no margin) fits B_j, the one with the best predicted value at the best N with
    F-hat + N s-hat <= B_j, at the point estimates (no margins), N at most the curve's end; first configuration on ties. A job
    capped at its curve's end keeps only the time its call needs, and the freed time is shared again among the device's other
    jobs. Returns [(job, device, configuration index, B_j, N)]."""
    Bp, D = batch.planning_ms, len(batch.devices)
    load, count = np.zeros(D), np.zeros(D)
    for j, d, p, n, t in rows:
        load[d] += t
        count[d] += 1
    F, s = batch.F_hat, batch.s_hat
    curve = lambda j, c: prediction.curves(batch.jobs[j], batch.configurations[c])  # noqa: E731

    def fit(j, c, share):
        return int(np.floor(max((share - F[j, c]) / s[j, c], 0.0)))

    def choose(j, d, share):
        on = [c for c in np.flatnonzero(batch.accepts[:, d]) if F[j, c] <= share + LOAD_TOL] or list(np.flatnonzero(batch.accepts[:, d]))
        best = None
        for c in on:
            v, n = curve(j, c).best_upto(min(fit(j, c, share), int(curve(j, c).end)))
            if best is None or v < best[0]:
                best = (v, int(c), n)
        return best
    share = {j: t + (Bp - load[d]) / count[d] for j, d, p, n, t in rows}
    device = {j: d for j, d, p, n, t in rows}
    best = {j: choose(j, device[j], share[j]) for j in share}
    for d in sorted(set(device.values())):
        mine, capped = [j for j in share if device[j] == d], set()
        while True:
            free = 0.0
            for j in mine:
                if j in capped:
                    continue
                _, c, n = best[j]
                if n >= 1 and n == int(curve(j, c).end) and fit(j, c, share[j]) > n:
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
    return sorted([(j, d, best[j][1], float(share[j]), int(best[j][2])) for j, d, p, n, t in rows], key=lambda r: (r[1], r[3]))


class WaterFilling:
    """Algorithm 2. With share_spare_time=False it returns the plan at the water level (the local search's start, kept as
    stored: the search starts before the spare time is shared); an idle job then has no call."""
    name = "water_filling"

    def __init__(self, share_spare_time=True):
        self.share = share_spare_time

    def plan(self, batch, prediction):
        rows, prob, b, value = solve(batch, prediction)
        regret = {batch.jobs[j]: float(prob.best_so_far[j][p][n] - b[j]) for j, d, p, n, t in rows}
        info = PlanInfo(float(value), regret)
        if self.share:
            fill = share_spare_time(rows, batch, prediction)
            return plan_of({batch.jobs[j]: [Call(d, batch.configurations[c], n)] for j, d, c, share, n in fill}), None, info
        return plan_of({batch.jobs[j]: [] if prob.idle[j] else [Call(d, batch.configurations[prob.pairs[p][1]], n)]
                        for j, d, p, n, t in rows}), None, info
