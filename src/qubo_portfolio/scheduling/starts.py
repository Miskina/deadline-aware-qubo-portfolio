"""Other starts of the local search (paper, App. C "Initialisation", tab:start; the run's `copies_explore/start_test.py`), at the
chosen policy's B'.

  EmptyStart   a start without calls: Repair then gives every job, hardest first, the call of least expected regret that fits
               (the run's start `empty`, with the search after it: `empty_start()`)
  FirstPass    Repair from the empty start and no step of the search (the run's `first_pass`: emax_plan.plan with max_moves = 0;
               here LocalSearch(EmptyStart(), transfer=False, max_moves=0))

The default start (water-filling before sharing) is `LocalSearch`'s default `start`; the greedy start is a
one-call baseline's plan.
"""
from __future__ import annotations

from collections.abc import Callable

from .local_search import ExpectedMax, LocalSearch, Objective
from .problem import Batch, Planned, Planner, Prediction
from .waterfill import ReferenceRule, all_pairs


class EmptyStart(Planner):
    """No call for any job."""

    name = "empty_start"

    def plan(self, batch: Batch, prediction: Prediction) -> Planned:
        return Planned({job: () for job in batch.jobs}, float("nan"))


class FirstPass(LocalSearch):
    """Algorithm 1 stopped after Repair: the local search from `start` (default: the empty start) with max_moves exchanges at
    most (0 by default). The value is V-hat of the repaired plan; moves and transfers are 0."""

    name = "first_pass"

    def __init__(self, start: Planner = EmptyStart(), objective: Objective = ExpectedMax(), transfer: bool = False,
                 reference: ReferenceRule = all_pairs, max_moves: int = 0) -> None:
        super().__init__(start, objective, transfer, reference, max_moves)


def empty_start(transfer: bool = True) -> LocalSearch:
    """The local search from the empty start (the run's `empty`: cp_Et, transfers on)."""
    return LocalSearch(EmptyStart(), ExpectedMax(), transfer)


STARTS: dict[str, Callable[[], Planner]] = {   # the run's names of the starts (CE/start jobs.csv.gz, column start)
    "empty": empty_start,
    "first_pass": FirstPass,
}
