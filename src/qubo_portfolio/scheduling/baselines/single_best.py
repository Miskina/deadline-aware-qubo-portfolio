"""The single best solver (paper, Sec. 6 and Table "ladder": per layout and deadline the single-algorithm queue with the lowest
mean loss on validation), as `scheduling_paper/v2/tools/sim_numbers.py` picked it."""
from collections.abc import Mapping, Sequence

import numpy as np

from ..problem import Batch, Planned, Planner, Prediction
from .queues import AlgorithmQueue
from .steps import OwnEnd


def method_order(algorithms: Sequence[str]) -> list[str]:
    """The algorithms in the order of their exported method names `queue+<algorithm>` (pandas' sorted columns: SA, bSB, dSB,
    tabu); the first of equal means is picked."""
    return sorted(algorithms, key=lambda a: f"queue+{a}")


def pick_single_best(losses: Mapping[tuple[str, float, str], Sequence[float]]) -> dict[tuple[str, float], str]:
    """losses: (layout, deadline, algorithm) -> the validation batch losses of that queue (as exported: %.8g). Per (layout,
    deadline) the algorithm of the lowest mean loss, each loss clipped at 0 first."""
    cells: dict[tuple[str, float], dict[str, float]] = {}
    for (layout, deadline, algorithm), x in losses.items():
        cells.setdefault((layout, deadline), {})[algorithm] = float(np.mean(np.clip(np.asarray(x, float), 0, None)))
    out = {}
    for key, means in cells.items():
        order = method_order(list(means))
        out[key] = min(order, key=lambda a: (means[a], order.index(a)))
    return out


class SingleBest(Planner):
    """The queue of the algorithm picked on validation for the batch's layout (its device types) and deadline (ms)."""

    name = "single_best"

    def __init__(self, picks: Mapping[tuple[tuple[str, ...], float], str], singles: Mapping[str, Mapping[str, str]],
                 own_end: OwnEnd | None = None, own_length_cap: bool = True) -> None:
        self.picks, self.singles, self.own_end, self.own_length_cap = picks, singles, own_end, own_length_cap

    def plan(self, batch: Batch, prediction: Prediction) -> Planned:
        a = self.picks[(tuple(batch.devices), float(batch.deadline_ms))]
        return AlgorithmQueue(a, self.singles[a], self.own_end, self.own_length_cap).plan(batch, prediction)
