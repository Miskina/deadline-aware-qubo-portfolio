"""The single best solver (paper, Sec. 6 and Table "ladder": per layout and deadline the single-algorithm queue with the lowest
mean loss on validation), picked by fitting/single_best.py."""
from collections.abc import Mapping

from ..problem import Batch, Planned, Planner, Prediction
from .queues import AlgorithmQueue
from .steps import OwnEnd


class SingleBest(Planner):
    """The queue of the algorithm picked on validation for the batch's layout (its device types) and deadline (ms)."""

    name = "single_best"

    def __init__(self, picks: Mapping[tuple[tuple[str, ...], float], str], singles: Mapping[str, Mapping[str, str]],
                 own_end: OwnEnd | None = None, own_length_cap: bool = True) -> None:
        self.picks, self.singles, self.own_end, self.own_length_cap = picks, singles, own_end, own_length_cap

    def plan(self, batch: Batch, prediction: Prediction) -> Planned:
        a = self.picks[(tuple(batch.devices), float(batch.deadline_ms))]
        return AlgorithmQueue(a, self.singles[a], self.own_end, self.own_length_cap).plan(batch, prediction)
