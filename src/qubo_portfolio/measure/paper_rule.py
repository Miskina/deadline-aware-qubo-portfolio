"""The paper's rule for a profile's grid of iteration counts (design note 8, part 1): three passes for SA, bSB, dSB and dSB on the
FPGA, one selection for tabu. Every value compared is 1e3 x the 11th-lowest gap of the 1,024 runs with the trivial bound (gap.py),
so every tolerance is in units of 1e-3 of C_Q.

1. Base grid up to L - 1 = ceil(n (1 + ln(1 + n density))), the length of a full-length run (a size rule, no time). Candidates
   round((L - 1) / 1.1^k) and 1; measured first: every 8th exponent k (and 1); then refinement with the base tolerance
   (SA 0.05: its cluster run; bSB, dSB, dSB/FPGA 0.1). Parent: experiments/budget_sized/{run,supek_sa,fpga_gen}.py, budget_grid.py.
2. Jump to a predicted 2 s count (29 Nov). Only if the curve still improves at its end (end_drop > 0.1) and the count N_max that
   a predicted 2 s call affords lies past it: candidates L - 1 and min(round((L - 1) 1.1^k), N_max), N_max measured first, then
   refinement between the two (tolerance 0.1). N_max = max over the configurations reading the set of floor((2000 - F_hat) /
   s_hat), timing models of 23 Nov, stored as a table (`jump_counts`). Parent: experiments/curve_extension/extend.py at commit
   c21243e, lines 88-140.
3. Doublings to 5 s (14 Dec). Only if the curve still improves at its end: candidates round(N_end 1.1^k) (rounding duplicates
   moved up by one); the 7th next (one doubling) while its measured call fits 5 s and it gains more than 0.1 over the previous
   one; a doubling that does not fit is replaced by the largest candidate before it that fits (bisection); then refinement of the
   new stretch (tolerance 0.1). Parent: experiments/curve_extension/extend_lib.py extend_while_improving.

Which instances got which passes (the record of the stored profiles):
- the 4,034 instances of the quality build of 23 Nov: base, jump, doublings (the only ones with a predicted 2 s count);
- the 239 with fewer than 50 variables: base and doublings;
- the 120 newest, measured on 14 Dec by one script per instance (workflow/measure/scripts/curve.py, `one_script`): base with
  tolerance 0.1 for every algorithm, then the doublings, which are not tried when the base end's own call is over 5 s.

Tabu: its profile is a selection of the checkpoints of its long run (a run of N moves is the first N moves of every longer run):
candidates the checkpoints from 1 up to the first at or past the moves a 5 s call affords on the faster machine, measured first
every 8th from the top (and the first), then refinement with tolerance 0.1 (workflow/measure/scripts/tabu_curve.py thin).
"""
import csv
import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from .. import gap, paths
from .profile_builder import GridRule, end_drop, refine


RANK = 11                  # the 11th lowest of 1,024 runs
RATIO = 1.1
TABU_RATIO = 1.05          # the ratio of tabu's checkpoints (its long run's own schedule)
START_EVERY = 8
BASE_TOLERANCE = {"sa": 0.05, "bsb": 0.1, "dsb": 0.1, "dsb_fpga": 0.1}
TOLERANCE = 0.1            # passes 2 and 3, tabu, and the base pass of the one-script instances
JUMP_BUDGET_MS = 2000.0
LIMIT_MS = 5000.0
DOUBLING = max(1, round(math.log(2) / math.log(RATIO)))   # 7 candidates at ratio 1.1
MAX_DOUBLINGS = 40


@dataclass(frozen=True)
class Instance:
    """What the rule needs of an instance: where it is, its size and its density (couplings / (n (n - 1) / 2))."""
    pool: str
    name: str
    n: int
    density: float


def value(L_Q, C_Q):
    """The value of a count: 1e3 x the 11th-lowest gap of its runs."""
    return lambda E: 1e3 * float(np.partition(gap.gap(E, L_Q, C_Q), RANK - 1)[RANK - 1])


def trace_steps(n, density):
    """L - 1 = ceil(n (1 + ln(1 + n density))): the length of a full-length run, the base grid's top."""
    return math.ceil(n * (1 + math.log1p(n * density)))


def log_grid(top, ratio=RATIO):
    """round(top / ratio^k) for k = 0, 1, ... down to 1, and 1; ascending, unique."""
    ks = np.arange(int(np.ceil(np.log(top) / np.log(ratio))) + 1)
    return np.unique(np.concatenate([np.maximum(np.round(top / ratio ** ks), 1), [1]]).astype(np.int64))


def every_kth_exponent(top, ratio=RATIO, k=START_EVERY):
    """The counts of log_grid(top) whose exponent is a multiple of k, and 1."""
    ks = np.arange(int(np.ceil(np.log(top) / np.log(ratio))) + 1)
    keep = ks[ks % k == 0]
    return np.unique(np.concatenate([np.maximum(np.round(top / ratio ** keep), 1), [1]]).astype(np.int64))


def improving(tolerance):
    """skip: 'flat_at_end' unless the value fell by more than the tolerance over the last doubling of the curve."""
    return lambda counts, values, top: None if end_drop(counts, values) > tolerance else "flat_at_end"


def base_pass(algorithm, instance, value, tolerance=None):
    """Pass 1: the log grid down from L - 1, every 8th exponent first, refined with the base tolerance."""
    tol = BASE_TOLERANCE[algorithm] if tolerance is None else tolerance
    return GridRule(name="base", top=lambda inst: trace_steps(inst.n, inst.density), candidates=lambda end, top: log_grid(top),
                    start=lambda N: every_kth_exponent(int(N[-1])), tolerance=tol, value=value)


def jump_candidates(end, top, ratio=RATIO):
    """end, then min(round(end ratio^k), top) for k = 1 .. ceil(log(top / end) / log ratio), unique."""
    N = np.unique(np.minimum(np.round(end * ratio ** np.arange(1, int(np.ceil(np.log(top / end) / np.log(ratio))) + 1)), top))
    return np.concatenate([[end], N.astype(np.int64)])


def jump_pass(N_max, value):
    """Pass 2 (29 Nov): if still improving at the end and N_max lies past it, N_max first, then refined back down to the end."""
    def skip(counts, values, top):
        if not end_drop(counts, values) > TOLERANCE:
            return "flat_at_end"
        return None if top > counts[-1] else "top_not_past_end"
    return GridRule(name="jump", top=lambda inst: int(N_max), skip=skip, candidates=jump_candidates,
                    start=lambda N: [N[0], N[-1]], tolerance=TOLERANCE, value=value)


def doubling_candidates(end, top=None, ratio=RATIO, steps=DOUBLING * MAX_DOUBLINGS):
    """round(end ratio^k) for k = 0 .. steps, strictly ascending (a rounding duplicate moved up by one)."""
    N = [int(end)]
    for k in range(1, steps + 1):
        N.append(max(int(round(end * ratio ** k)), N[-1] + 1))
    return np.asarray(N, np.int64)


def extend_pass(fits, value, one_script=False):
    """Pass 3 (14 Dec): doublings while each fits (`fits(N)`: the measured call within 5 s) and gains more than 0.1, the cut by
    bisection, then refinement. one_script: not tried when the end itself does not fit ('end_past_limit')."""
    flat = improving(TOLERANCE)

    def skip(counts, values, top):
        if one_script and not fits(int(counts[-1])):
            return "end_past_limit"
        return flat(counts, values, top)
    return GridRule(name="extend", skip=skip, candidates=doubling_candidates, tolerance=TOLERANCE, value=value,
                    go_on=lambda before, after: before - after > TOLERANCE, step=DOUBLING, fits=fits, max_steps=MAX_DOUBLINGS)


@cache
def jump_counts(data: Path = paths.DATA) -> dict[tuple[str, str], int]:
    """{(instance, algorithm): N_max}: the predicted 2 s counts of pass 2, for the 4,034 instances it considered."""
    with open(paths.within(data, paths.JUMP_COUNTS), newline="") as f:
        return {(r["instance"], r["algorithm"]): int(r["N_max"]) for r in csv.DictReader(f)}


def paper_passes(algorithm, instance, *, fits, one_script=False, value_of=None):
    """The passes that built the stored profile of `algorithm` on `instance` (sa, bsb, dsb, dsb_fpga). fits(N): whether a call of N
    iterations fits 5 s on the set's deployment device. one_script: the instance is one of the 120 measured by one script on
    14 Dec. value_of: the value function (default: from the instance's trivial bound)."""
    v = value_of or value(*gap.bound(instance.pool, instance.name))
    if one_script:
        return [base_pass(algorithm, instance, v, TOLERANCE), extend_pass(fits, v, one_script=True)]
    passes = [base_pass(algorithm, instance, v)]
    N_max = jump_counts().get((instance.name, algorithm))
    if N_max is not None:
        passes.append(jump_pass(N_max, v))
    return passes + [extend_pass(fits, v)]


# ---------------------------------------------------------------- tabu
def within_time(budget_ms, F_ms, s_ms):
    """The count a call of budget_ms affords, F + s N <= budget, at least 1."""
    return int(np.floor(max((budget_ms - F_ms) / s_ms, 1.0)))


def tabu_candidates(checkpoints, n_budget):
    """The checkpoints from 1 up to the first at or past n_budget."""
    G = np.asarray(checkpoints, np.int64)
    if G[0] != 0:
        raise ValueError("the long run has no start states")
    if G[-1] < n_budget:
        raise ValueError(f"the long run ends at {G[-1]} moves, a {LIMIT_MS:g} ms call affords {n_budget}")
    return G[1:max(int(np.searchsorted(G, n_budget)), 1) + 1]


def tabu_start(N):
    """Every 8th candidate counted down from the top, and the first."""
    return N[sorted({0, *range(len(N) - 1, -1, -START_EVERY)})]


def tabu_pass(checkpoints, n_budget, value):
    return GridRule(name="tabu", top=lambda inst: int(n_budget), candidates=lambda end, top: tabu_candidates(checkpoints, top),
                    start=tabu_start, tolerance=TOLERANCE, value=value)


def tabu_selection(checkpoints, rows, n_budget, value):
    """The indices of the long run's rows that make tabu's profile: row 0 (the start states) and the checkpoints the refinement
    keeps up to the first at or past n_budget."""
    G = np.asarray(checkpoints, np.int64)
    N = tabu_candidates(G, n_budget)
    first = np.flatnonzero(G == N[0])[0]
    v = [value(rows[first + i]) for i in range(len(N))]
    keep = refine(N, np.flatnonzero(np.isin(N, tabu_start(N))), lambda i: v[i], TOLERANCE)
    return np.r_[0, first + np.asarray(sorted(set(keep)), np.int64)]
