"""How much of simulated annealing's schedule is hot: the share of its sweeps, on the geometric schedule from T_start to T_END, before the
temperature falls to the median size of a flip's energy change at random starts. SA's time per iteration depends on it: hot sweeps accept
more flips. The random starts follow the solver's numbering of the variables."""
import math

import numpy as np
import scipy.sparse as sp

from .groups import Values
from .problem import Problem

T_END = 1e-8     # the solver's last temperature
STARTS = 4


def hot_share(p: Problem) -> Values:
    Q, h = p.as_solved
    T_start = max(float(abs(Q).sum(axis=1).max()), float(np.abs(h).max())) / math.log(2)     # as the solver sets it
    if T_start <= T_END:
        return {"hot_share": 0.0}
    diagonal, rng = Q.diagonal(), np.random.default_rng(0)
    off = Q - sp.diags_array(diagonal)
    starts = [rng.integers(0, 2, len(h)).astype(np.float64) for _ in range(STARTS)]
    changes = np.concatenate([(1 - 2 * x) * (h + diagonal + 2 * (off @ x)) for x in starts])
    median = float(np.median(np.abs(changes))) or 1e-300
    return {"hot_share": float(np.clip(math.log(T_start / median) / math.log(T_start / T_END), 0, 1))}
