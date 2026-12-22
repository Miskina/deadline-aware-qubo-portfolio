"""Functions shared by the planners (water-filling, the local search and the sharing rules)."""
from __future__ import annotations

import numpy as np


def longest_call(budget: float, F: float, s: float) -> int:
    """The longest call that fits: the most iterations N with F + N s <= budget, as floor(max((budget - F) / s, 0)); 0 also when
    the set-up alone does not fit (the caller decides whether such a call is admissible)."""
    return int(np.floor(max((budget - F) / s, 0.0)))
