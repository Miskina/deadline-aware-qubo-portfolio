"""Validation. Picking the single best solver (paper, Sec. 6 and Table "ladder"): per layout and deadline the single-algorithm queue
with the lowest mean batch loss, as `scheduling_paper/v2/tools/sim_numbers.py` did."""
from collections.abc import Mapping, Sequence

import numpy as np


def method_order(algorithms: Sequence[str]) -> list[str]:
    """The algorithms in the order of their exported method names `queue+<algorithm>` (pandas' sorted columns: SA, bSB, dSB,
    tabu); the first of equal means is picked."""
    return sorted(algorithms, key=lambda a: f"queue+{a}")


def pick_single_best(losses: Mapping[tuple[str, float, str], Sequence[float]]) -> dict[tuple[str, float], str]:
    """losses: (layout, deadline, algorithm) -> the validation batch losses of that queue (as exported: %.8g). Per (layout,
    deadline) the algorithm of the lowest mean batch loss."""
    cells: dict[tuple[str, float], dict[str, float]] = {}
    for (layout, deadline, algorithm), x in losses.items():
        cells.setdefault((layout, deadline), {})[algorithm] = float(np.mean(np.asarray(x, float)))
    out = {}
    for key, means in cells.items():
        order = method_order(list(means))
        out[key] = min(order, key=lambda a: (means[a], order.index(a)))
    return out
