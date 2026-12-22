"""The reachable-best reference and the selection (design note 20) on constructed cases."""
import unittest

import numpy as np
import pandas as pd

from qubo_portfolio.data.profiles import Profile
from qubo_portfolio.evaluation import reference
from qubo_portfolio.evaluation.results.tables import TableError
from qubo_portfolio.fitting import selection
from qubo_portfolio.scheduling.problem import RANK


def profile(kth, grid):
    """A profile whose RANK-th lowest value at each count is `kth`."""
    return Profile(np.array(grid), np.array(kth, float)[:, None] + np.arange(-(RANK - 1), 3) * 0.01)


class Reference(unittest.TestCase):
    P = {"a": profile([8, 4, 6, 2], [0, 1, 2, 4]), "b": profile([5, 5, 5, 1], [0, 1, 2, 8])}

    def test_running_minimum(self):
        m = reference.running_minimum(self.P["a"], 0.0, 10.0, 100)       # stops at the profile's end
        between = 0.1 * (6 - 4 * np.log(1.5) / np.log(2))                  # n = 3, linear in log n between counts 2 and 4
        np.testing.assert_allclose(m, [0.8, 0.4, 0.4, between, 0.2])
        self.assertEqual(len(reference.running_minimum(self.P["a"], 0.0, 10.0, 2)), 3)

    def test_reachable_values_by_hand(self):
        F, s = np.array([10.0, 10.0, 50.0]), np.array([1.0, 5.0, 1.0])
        v = reference.reachable_values(self.P, ["a", "a", "b"], (0.0, 10.0), F, s, [9.0, 10.0, 11.0, 50.0, 1000.0])
        np.testing.assert_allclose(v, [[np.inf] * 3, [0.8, 0.8, np.inf], [0.4, 0.8, np.inf], [0.2, 0.2, 0.5], [0.2, 0.2, 0.1]])
        self.assertTrue(np.isfinite(reference.reachable_values(self.P, ["a"], (0.0, 10.0), np.array([10 + 5e-10]), np.array([1.0]), [10.0])).all())

    def test_best_over_the_layout(self):
        v = np.array([[np.inf, 0.3, 0.1], [0.2, 0.3, 0.1], [np.inf, np.inf, 0.1]])
        np.testing.assert_array_equal(reference.reachable_best(v, np.array([True, True, False]), 0.9), [0.3, 0.2, 0.9])
        got = reference.best_by_algorithm(v[1:2], ["SA", "SA", "dSB"])
        self.assertEqual({a: x.tolist() for a, x in got.items()}, {"SA": [0.2], "dSB": [0.1]})

    def test_winner(self):
        self.assertEqual(reference.winner({"SA": 0.0, "bSB": 0.02, "dSB": 1.0, "tabu": 0.011}), "SA")
        self.assertEqual(reference.winner({"SA": 0.0, "bSB": 0.01, "dSB": 1.0, "tabu": 1.0}), reference.SEVERAL)
        self.assertEqual(reference.winner({"SA": 0.0, "bSB": 0.0, "dSB": 0.005, "tabu": 0.01}), reference.ALL)


def table(cells, split="validation"):
    """cells: {deadline: {policy: losses}}."""
    return pd.DataFrame([dict(split=split, layout="l", deadline_ms=B, batch=b, policy=p, loss=x)
                         for B, by in cells.items() for p, xs in by.items() for b, x in enumerate(xs)])


class Select(unittest.TestCase):
    def test_mean_rank_not_mean_loss(self):
        s = selection.select(table({1: {"p": [9, 9], "q": [0, 1]}, 2: {"p": [1, 1], "q": [2, 2]}, 3: {"p": [1, 1], "q": [2, 2]}}), ["p", "q"])
        self.assertEqual(s.chosen, "p")
        self.assertEqual(s.ranks.cells_first.tolist(), [2, 1])
        self.assertAlmostEqual(s.ranks.mean_rank[0], 4 / 3)
        self.assertAlmostEqual(s.ranks.mean_loss[1], 1.5)

    def test_ties(self):
        s = selection.select(table({1: {"p": [1], "q": [1]}}), ["q", "p"])
        self.assertEqual((s.ranks.mean_rank.tolist(), s.ranks.cells_first.tolist(), s.chosen), ([1.5, 1.5], [0, 0], "q"))
        # equal mean ranks of 2: p by ranks 1, 3, q by 2, 2: more cells first decides against the order
        s = selection.select(table({1: {"p": [1], "q": [2], "r": [3]}, 2: {"p": [3], "q": [2], "r": [1]}}), ["q", "p", "r"])
        self.assertEqual(s.ranks.policy.tolist(), ["p", "r", "q"])

    def test_refusals(self):
        good = {1: {"p": [1, 2], "q": [1, 2]}}
        bad = [table(good, "test"), table({1: {"p": [1, 2], "q": [1]}}), table({1: {"p": [1, np.nan], "q": [1, 2]}}), table({1: {"p": [1, 2]}}),
               pd.concat([table(good), table(good)])]
        for t in bad:
            with self.assertRaises(TableError):
                selection.select(t, ["p", "q"])

    def test_candidates(self):
        self.assertEqual(len(set(selection.CANDIDATES)), 7)


if __name__ == "__main__":
    unittest.main()
