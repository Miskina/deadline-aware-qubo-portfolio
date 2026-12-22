"""One-sided tests from bootstrap draws (design note 14, §5 "Decision rules"; author, 21 Dec).

For a contrast with a positive claim (comparator minus policy > 0) the one-sided bootstrap p-value is
p = (1 + #{draws <= 0}) / (1 + R), from the draws, grouping and seed of the interval it accompanies (R = the number of finite
draws). Holm controls the family-wise error over separately reported decisions; the intersection-union test supports ONE claim
that holds at every deadline: it rejects only if every component does at level alpha (its p-value is the largest)."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def p_one_sided(draws: np.ndarray) -> float:
    """p of H0: contrast <= 0 against a positive contrast."""
    x = np.asarray(draws, np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        raise ValueError("no finite draws")
    return float((1 + np.count_nonzero(x <= 0)) / (1 + len(x)))


def holm(p: Sequence[float], alpha: float = .05) -> tuple[np.ndarray, np.ndarray]:
    """Holm's step-down: (adjusted p-values, rejected) in the input order; adjusted p = max over the earlier steps of
    min(1, (m - k) p_(k)), k = 0..m-1 in increasing p."""
    x = np.asarray(p, np.float64)
    m = len(x)
    order = np.argsort(x, kind="stable")
    adjusted = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * float(x[i])))
        adjusted[i] = running
    return adjusted, adjusted <= alpha


def intersection_union(p: Sequence[float], alpha: float = .05) -> tuple[float, bool]:
    """(p, rejected) of the union null 'the contrast is <= 0 at some component': p = max p_i, rejected iff every p_i <= alpha."""
    worst = float(np.max(np.asarray(p, np.float64)))
    return worst, worst <= alpha
