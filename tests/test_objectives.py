"""Planning on averages and with one call (scheduling.objectives, prediction.performance.average_profile), on constructed batches."""
import unittest
from typing import Any

import fakes
import numpy as np

from qubo_portfolio.prediction.performance.average_profile import AverageProfile, average, average_state
from qubo_portfolio.prediction.performance.prediction import NeighbourProfiles
from qubo_portfolio.scheduling import local_search as ls
from qubo_portfolio.scheduling import objectives as ob
from qubo_portfolio.scheduling.problem import RANK, Call, Planned, Planner


class Fixed(Planner):
    """A start without calls, or with the given ones."""
    name = "fixed"

    def __init__(self, calls=None):
        self.calls = calls

    def plan(self, batch, prediction):
        return Planned(self.calls or {j: () for j in batch.jobs}, float("nan"))


class Predictions:
    def __init__(self, rng, batch, L=3, end=40):
        draws = lambda: np.sort(np.minimum.accumulate(rng.random((L, end + 1, RANK)), axis=1), axis=2)  # noqa: E731
        w = rng.random((len(batch.jobs), L))
        self.of = {j: fakes.Profiles(x / x.sum(), {c: draws() for c in batch.configurations}) for j, x in zip(batch.jobs, w)}

    def possible_profiles(self, job):
        return self.of[job]


def cases(n=25) -> Any:
    for seed in range(n):
        rng = np.random.default_rng(seed)
        b = fakes.batch(rng, jobs=int(rng.integers(1, 5)), devices=2, configurations=3, Bp=float(rng.choice([25, 60, 100])))
        yield b, Predictions(rng, b)


def states(batch, prediction, planned: Any):
    out = [ls.job_state(batch, q, prediction.possible_profiles(j)) for q, j in enumerate(batch.jobs)]
    return out, ob.measures(out, [planned.counts["order"][j] for j in batch.jobs])


class Search(unittest.TestCase):
    def fits(self, batch, plan):
        load = np.zeros(len(batch.devices))
        for q, j in enumerate(batch.jobs):
            for c in plan[j]:
                load[c.device] += batch.planned_ms(q, c)
        self.assertTrue((load <= batch.planning_ms + 1e-6).all())

    def test_defaults_are_the_local_search(self):
        for b, p in cases():
            mine, theirs = ob.ObjectiveSearch(Fixed()).plan(b, p), ls.LocalSearch(Fixed()).plan(b, p)
            self.assertEqual((mine.plan, mine.value, mine.job_values), (theirs.plan, theirs.value, theirs.job_values))
            self.assertEqual(states(b, p, mine)[1][0], mine.value)

    def test_one_call(self):
        several = 0
        for b, p in cases():
            for objective, tie in ((ls.ExpectedMax(), False), (ob.MaxExpected(), True)):
                one = ob.ObjectiveSearch(Fixed(), objective, one_call=True, tie_step=tie).plan(b, p)
                self.assertTrue(all(len(c) <= 1 for c in one.plan.values()))
                self.fits(b, one.plan)
                several += any(len(c) > 1 for c in ob.ObjectiveSearch(Fixed(), objective, tie_step=tie).plan(b, p).plan.values())
        self.assertGreater(several, 0)

    def test_the_tie_step(self):
        """It never raises the largest expected regret, leaves the search before it as it was, and lowers some job's regret."""
        settled = 0
        for b, p in cases():
            plain, tied = (ob.ObjectiveSearch(Fixed(), ob.MaxExpected(), tie_step=t).plan(b, p) for t in (False, True))
            self.assertLessEqual(tied.value, plain.value)
            self.assertEqual([plain.counts[k] for k in ("moves", "transfers")], [tied.counts[k] for k in ("moves", "transfers")])
            self.fits(b, tied.plan)
            for j in b.jobs:
                self.assertLessEqual(tied.job_values[j], plain.job_values[j] + 1e-15)
            settled += int(str(tied.counts["settled"]))
        self.assertGreater(settled, 0)
        with self.assertRaises(ValueError):
            ob.ObjectiveSearch(Fixed(), ls.ExpectedMax(), tie_step=True)

    def test_measures(self):
        """max E[Z] is at most E[max Z] for every plan, and is what MaxExpected reports."""
        for b, p in cases():
            planned = ob.ObjectiveSearch(Fixed(), ob.MaxExpected(), tie_step=True).plan(b, p)
            largest, mean = states(b, p, planned)[1]
            self.assertLessEqual(mean, largest + 1e-15)
            self.assertEqual(mean, planned.value)

    def test_the_objective_by_hand(self):
        f = ob.MaxExpected()
        w = np.array([.25, .75])
        others = f.others([(np.array([0., 4.]), w), (np.array([2., 2.]), w)])          # means 3 and 2
        np.testing.assert_array_equal(f.value(others, np.array([[0., 0.], [4., 4.]]), w), [3., 4.])
        np.testing.assert_array_equal(f.value(f.others([]), np.array([[-1., -1.]]), w), [-1.])


class Training:
    """Two training profiles measured at N = 0, 1, 10; the value is the largest of the lowest draws."""
    def __init__(self):
        self.draws = np.sort(np.random.default_rng(5).random((2, 11, RANK)), axis=2)
        self.draws[0, 3], self.draws[1, 3] = 0.0, 0.0

    def end(self, s, j): return 10
    def knots(self, s, j): return np.arange(11)
    def lowest(self, s, j, Ns): return self.draws[j][np.minimum(Ns, 10)]
    def value(self, s, j, Ns): return self.draws[j][np.minimum(Ns, 10), RANK - 1]


class Average(unittest.TestCase):
    def setUp(self):
        self.near = NeighbourProfiles(Training(), [0, 1], [.25, .75], {"c0": "s"})   # type: ignore[arg-type]
        self.batch = fakes.batch(np.random.default_rng(0), jobs=1, devices=1, configurations=1, Bp=60.0)

    def test_one_profile(self):
        x, D = AverageProfile(self.near), self.near.training.draws   # type: ignore[attr-defined]
        np.testing.assert_allclose(x.lowest("c0", np.array([0, 7]))[0], .25 * D[0, [0, 7]] + .75 * D[1, [0, 7]])
        self.assertEqual(x.best_single("c0", 10)[0], 0.0)
        self.assertGreater(x.best_single("c0", 2)[0], 0.0)

    def test_the_state_keeps_the_neighbours_candidates(self):
        near, mean = ls.job_state(self.batch, 0, self.near), average_state(self.batch, 0, self.near)
        self.assertEqual(near.calls, mean.calls)
        np.testing.assert_array_equal(mean.draws, average(near.weights, near.draws))
        self.assertEqual(len(mean.weights), 1)
        self.assertIsInstance(near.calls[0], Call)


if __name__ == "__main__":
    unittest.main()
