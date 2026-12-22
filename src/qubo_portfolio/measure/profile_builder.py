"""The profile builder (design note 5): a profile measured on a grid of iteration counts chosen pass by pass.

A profile is the final energies of the runs of one algorithm on one instance at a grid of counts N: row 0 holds the start states
(N = 0), every other row a fresh call of N iterations. The builder knows neither devices nor algorithms: a GridSampler measures
the runs at a count, and a list of GridRules (the passes) says which counts to measure. Each pass, on the profile so far:

    skip           a reason not to run at all (e.g. the curve is already flat at its end), or None
    candidates     the counts the pass may measure, from the profile's current end (or from 1) up to its top count
    start          the candidates it measures first
    continuation   (when go_on is given) from the end, the candidate `step` places further, while that call fits the time limit
                   (`fits`) and go_on says the step improved the value; a step that does not fit is replaced by the largest
                   candidate before it that fits (bisection)
    refinement     then, between measured candidates, the one nearest the log-midpoint of every interval whose value misses the
                   linear-in-log-N interpolation of its ends by more than the tolerance, and both halves again

A count is measured once; a later pass that asks for it again gets the stored row. The value of a count is what the passes
compare (in the paper: 1e3 x the 11th-lowest gap of the runs, `paper_rule.value`).
"""
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence

import numpy as np

RUNS = 1024

Value = Callable[[np.ndarray], float]
TopCount = Callable[[Any], int]                       # instance -> the largest count a pass may measure


class GridSampler(Protocol):
    name: str

    def prepare(self, instance, seed: int) -> None: ...      # load the instance onto the device, fix the seed
    def sample(self, N: int, runs: int) -> np.ndarray: ...   # (runs,) float64 final energies in run order; N = 0: the start states
    def settings(self) -> dict: ...                          # what the metadata file records: device, threads, time step, version


@dataclass(frozen=True)
class GridRule:
    """One pass. `candidates(end, top)`: ascending counts >= 1 (end = the profile's last count so far, 0 if none; when end > 0 the
    first candidate is the end itself). `start(candidates)`: the counts measured first. `skip(counts, values, top)`: a reason not to
    run, or None. With `go_on(value before, value after)` the pass continues past the end in steps of `step` candidates while each
    step fits (`fits(N)`, None: always) and go_on holds, at most `max_steps` steps; then refines what it added."""
    name: str
    candidates: Callable[[int, int | None], np.ndarray]
    tolerance: float
    value: Value
    start: Callable[[np.ndarray], Sequence[int] | np.ndarray] | None = None
    top: TopCount | None = None
    skip: Callable[[np.ndarray, np.ndarray, int | None], str | None] | None = None
    go_on: Callable[[float, float], bool] | None = None
    step: int = 1
    fits: Callable[[int], bool] | None = None
    max_steps: int = 40


@dataclass(frozen=True)
class Profile:
    counts: np.ndarray        # ascending, from 0
    energies: np.ndarray      # (len(counts), runs), runs in run order
    order: list               # the counts in the order they were measured (0 first)
    info: dict = field(default_factory=dict)   # per pass: what it did; sampler settings, seed, runs


def refine(N, start, value_at, tolerance):
    """The refinement (parent budget_grid.refine): measure the indices `start` of the ascending candidates N, then repeatedly the
    candidate nearest the log-midpoint of the last interval on the stack; when its value misses the linear-in-log-N interpolation
    of the interval's ends by more than the tolerance, push both halves. Returns the visited indices in order."""
    x = np.log(np.asarray(N, float))
    order, val = [], {}
    for i in start:
        val[int(i)] = value_at(int(i))
        order.append(int(i))
    todo = list(zip(sorted(val)[:-1], sorted(val)[1:]))
    while todo:
        a, b = todo.pop()
        inside = np.arange(a + 1, b)
        if not len(inside):
            continue
        m = int(inside[np.argmin(np.abs(x[inside] - (x[a] + x[b]) / 2))])
        val[m] = value_at(m)
        order.append(m)
        t = (x[m] - x[a]) / (x[b] - x[a])
        if abs((1 - t) * val[a] + t * val[b] - val[m]) > tolerance:
            todo += [(a, m), (m, b)]
    return order


def end_drop(counts, values):
    """How much the value fell from the measured count nearest half the end (in log N) to the end (parent extend_lib.end_drop)."""
    counts, values = np.asarray(counts, float), np.asarray(values, float)
    o = np.argsort(counts)
    counts, values = counts[o], values[o]
    if len(counts) < 2:
        return 0.0
    h = int(np.argmin(np.abs(np.log(counts[:-1]) - np.log(counts[-1] / 2))))
    return float(values[h] - values[-1])


class _Measurements:
    """The rows measured so far; each count is measured once."""

    def __init__(self, sampler, runs):
        self.sampler, self.runs = sampler, runs
        self.rows, self.order = {}, []

    def row(self, N):
        N = int(N)
        if N not in self.rows:
            self.rows[N] = np.asarray(self.sampler.sample(N, self.runs), np.float64)
            self.order.append(N)
        return self.rows[N]

    @property
    def counts(self):
        return np.asarray(sorted(c for c in self.rows if c > 0), np.int64)

    @property
    def end(self):
        c = self.counts
        return int(c[-1]) if len(c) else 0


def _continue(rule, N, m, value, record):
    """The continuation past the end N[0] (parent extend_lib.extend_while_improving): steps of rule.step candidates while each fits
    and improves; a step that does not fit -> bisection for the largest fitting candidate before it; then refinement of the stretch.
    Returns the visited indices in order and the reason it stopped."""
    vals, visited = {0: value(N[0])}, []

    def probe(i, phase):
        ok = phase == "refine" or rule.fits is None or bool(rule.fits(int(N[i])))
        record["calls"].append(dict(N=int(N[i]), phase=phase, kept=ok))
        if ok:
            vals[i] = value(N[i])
            visited.append(i)
        return ok

    last, reason = 0, "max_steps"
    for _ in range(rule.max_steps):
        k = last + rule.step
        if k >= len(N):
            reason = "no_candidates"
            break
        if not probe(k, "doubling"):
            lo, hi = last, k
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if probe(mid, "cut"):
                    lo = mid
                else:
                    hi = mid
            last = max(last, lo)
            reason = "limit"
            break
        before, last = vals[last], k
        if not rule.go_on(before, vals[k]):
            reason = "flat"
            break
    if last > 0:
        def value_at(i):
            if i not in vals:
                probe(i, "refine")
            return vals[i]
        refine(N[:last + 1], sorted(i for i in vals if i <= last), value_at, rule.tolerance)
    return visited, reason


def run_pass(rule, m, instance):
    """Apply one pass to the measurements m; returns its record (what it measured, in which order, and why it stopped)."""
    top = None if rule.top is None else int(rule.top(instance))
    counts = m.counts
    record: dict[str, Any] = dict(name=rule.name, top=top, reason=None, order=[], calls=[], new=[])
    if rule.skip is not None:
        record["reason"] = rule.skip(counts, np.asarray([rule.value(m.rows[c]) for c in counts], float), top)
        if record["reason"] is not None:
            return record
    before = set(m.rows)
    N = np.asarray(rule.candidates(m.end, top), np.int64)
    if len(N) == 0 or np.any(np.diff(N) <= 0) or N[0] < 1:
        raise ValueError(f"pass {rule.name}: candidates must ascend from at least 1")
    value = lambda c: rule.value(m.row(c))  # noqa: E731
    if rule.go_on is None:
        start = np.flatnonzero(np.isin(N, np.asarray(rule.start(N), np.int64)))
        visited = refine(N, start, lambda i: value(N[i]), rule.tolerance)
    else:
        if m.end == 0 or N[0] != m.end:
            raise ValueError(f"pass {rule.name}: a continuation starts at the profile's end")
        visited, record["reason"] = _continue(rule, N, m, value, record)
    record["order"] = [int(N[i]) for i in visited]
    record["new"] = sorted(int(c) for c in set(m.rows) - before)
    return record


def build_profile(sampler, instance, *, passes, runs=RUNS, seed=0):
    """Measure a profile: prepare the sampler, measure the start states (N = 0), then apply the passes in order."""
    sampler.prepare(instance, seed)
    m = _Measurements(sampler, runs)
    m.row(0)
    records = [run_pass(rule, m, instance) for rule in passes]
    counts = np.asarray(sorted(m.rows), np.int64)
    return Profile(counts=counts, energies=np.stack([m.rows[c] for c in counts]), order=list(m.order),
                   info=dict(passes=records, sampler=sampler.settings(), seed=seed, runs=runs))
