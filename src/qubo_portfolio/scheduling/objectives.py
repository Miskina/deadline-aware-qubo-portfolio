"""Planning on averages and planning one call per job (paper, App. C "Planning objective and number of calls"; design note 24): what
the local search needs to minimise the largest of the jobs' expected regrets instead of the expected largest regret.

  MaxExpected      the objective max_j E[Z_j]
  settle           the step after the search that breaks ties: improving one job often leaves the largest regret unchanged
  OneCallState     a job that keeps one call
  ObjectiveSearch  the local search with these, and with a rule that builds the jobs' states (the average profile's is
                   prediction.performance.average_profile.average_state)
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import fields, replace

import numpy as np

from .local_search import (
    MAX_MOVES,
    MIN_GAIN,
    TIME_TOL,
    Atom,
    ExpectedMax,
    JobState,
    LocalSearch,
    Moves,
    Objective,
    OthersCurve,
    device_loads,
    job_state,
    repair,
    search,
)
from .problem import Batch, Call, Planned, Planner, PossibleProfiles, Prediction, plan_of
from .waterfill import ReferenceRule, WaterFilling, all_pairs, lower_each_device

StateRule = Callable[[Batch, int, PossibleProfiles, ReferenceRule], JobState]


class MaxExpected(Objective):
    """max_j E[Z_j]: the largest of the jobs' expected regrets. The other jobs' part is one number, their largest."""

    def others(self, atoms: list[Atom]) -> OthersCurve:
        if not atoms:
            return None
        m = np.array([max(float(r @ w) for r, w in atoms)])
        return m, m

    def value(self, curve: OthersCurve, R: np.ndarray, w: np.ndarray) -> np.ndarray:
        own = R @ w
        return own if curve is None else np.maximum(curve[0][0], own)


class OneCallState(JobState):
    """A job that has a call only exchanges it; without one it may still get its first. The moves that would add a call stay in the
    table at an infinite regret, so no step takes them. Taking them out instead changes the size of the matrix products, hence the last
    bits of the other moves' values, and with them which of two equal moves is taken (6 of the study's 5,325 batches, design note 24)."""

    @classmethod
    def of(cls, x: JobState) -> OneCallState:
        return cls(**{f.name: getattr(x, f.name) for f in fields(JobState) if f.init})

    def moves(self) -> Moves:
        if self._moves is None:
            m = super().moves()
            self._moves = replace(m, R=np.where((m.out >= 0)[:, None], m.R, np.inf)) if self.S else m
        return self._moves


def expected_regrets(states: Sequence[JobState]) -> np.ndarray:
    return np.array([float(x.regret @ x.weights) for x in states])


def settle(states: list[JobState], batch: Batch, min_gain: float = MIN_GAIN, max_moves: int = MAX_MOVES) -> int:
    """Moves of one job that lower its own expected regret by more than min_gain and fit its device's free time. Each step takes,
    among the jobs' best such moves, the one that leaves the lexicographically smallest regrets sorted from the largest (ties: the
    smaller change of time), until none is left. In place; returns the number of moves."""
    for done in range(max_moves):
        free, mean, best = batch.planning_ms - device_loads(states, len(batch.devices)), expected_regrets(states), None
        for q, x in enumerate(states):
            if not len(x.t):
                continue
            m = x.moves()
            own = m.R @ x.weights
            ok = np.flatnonzero((own < mean[q] - min_gain) & (m.new >= 0) & (m.need <= free[m.dev] + TIME_TOL))
            if len(ok):
                i = ok[np.lexsort((m.dt[ok], own[ok]))[0]]
                key = (tuple(sorted([*np.delete(mean, q), own[i]], reverse=True)), float(m.dt[i]))
                if best is None or key < best[0]:
                    best = (key, q, int(i))
        if best is None:
            return done
        states[best[1]].apply(best[2])
    return max_moves


class ObjectiveSearch(LocalSearch):
    """`LocalSearch` with three more choices: `state`, how a job's state is built (default: on its possible profiles); `one_call`,
    no job gets a second call; `tie_step`, `settle` after the search (for MaxExpected). With the defaults it is LocalSearch.
    Planned: the objective's value, each job's expected regret on its state, and the counts, with `settled`."""

    name = "objective_search"

    def __init__(self, start: Planner = WaterFilling(all_pairs, (lower_each_device,)), objective: Objective = ExpectedMax(),
                 state: StateRule = job_state, one_call: bool = False, tie_step: bool = False, transfer: bool = True,
                 reference: ReferenceRule = all_pairs, max_moves: int = MAX_MOVES) -> None:
        if tie_step and not isinstance(objective, MaxExpected):
            raise ValueError("the tie step is defined for the largest expected regret only")
        super().__init__(start, objective, transfer, reference, max_moves)
        self.state, self.one_call, self.tie_step = state, one_call, tie_step

    def plan(self, batch: Batch, prediction: Prediction) -> Planned:
        start = self.start.plan(batch, prediction).plan
        states: list[JobState] = [self.state(batch, j, prediction.possible_profiles(job), self.reference) for j, job in enumerate(batch.jobs)]
        if self.one_call:
            states = [*map(OneCallState.of, states)]
        for x, S in zip(states, repair(states, start, batch)):
            x.set(S)
        value, count = search(states, batch, self.objective, self.transfer, max_moves=self.max_moves)
        settled = settle(states, batch, max_moves=self.max_moves) if self.tie_step else 0
        if settled:
            value = float(expected_regrets(states).max())
        chosen = {job: [x.calls[a] for a in x.S] for job, x in zip(batch.jobs, states)}
        return Planned(plan_of(chosen), value, dict(zip(batch.jobs, expected_regrets(states).tolist())),
                       dict(count, settled=settled, order=chosen))


def measures(states: list[JobState], chosen: Sequence[Sequence[Call]]) -> tuple[float, float]:
    """(E[max_j Z_j], max_j E[Z_j]) of a plan, given per job its calls among the state's candidates. Sets the states."""
    for x, own in zip(states, chosen):
        x.set([x.calls.index(c) for c in own])
    objective = ExpectedMax()
    first = states[0]
    value = objective.value(objective.others([(x.regret, x.weights) for x in states[1:]]), first.regret[None], first.weights)[0]
    return float(value), float(expected_regrets(states).max())
