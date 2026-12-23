"""Training the performance predictors, on small made-up data."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from qubo_portfolio.data import features
from qubo_portfolio.data.profiles import Profile
from qubo_portfolio.fitting.performance import folds, targets, tuning
from qubo_portfolio.fitting.performance.forest import Grower
from qubo_portfolio.prediction.performance import Forest, Standardiser


class Features(unittest.TestCase):
    def test_the_models_columns_are_named_once_and_hold_no_dropped_group(self):
        self.assertEqual((len(features.PERFORMANCE), len(set(features.PERFORMANCE))), (74, 74))
        self.assertFalse(set(features.PERFORMANCE) & {*features.SAMPLED_TRIANGLES, *features.LANCZOS})

    def test_a_constant_column_is_dropped(self):
        x = pd.DataFrame({"a": [1., 2., 3.], "same": [5., 5., 5.], "b": [0., 0., 3.]})
        s = Standardiser.fit(x)
        self.assertEqual(s.columns, ("a", "b"))
        np.testing.assert_allclose(s(x)[:, 0], [-1, 0, 1])


class Targets(unittest.TestCase):
    def test_counts(self):
        c = targets.counts(1001)
        self.assertEqual((len(c), c[0], c[-1]), (24, 1, 1000))
        self.assertTrue((np.diff(c) >= 0).all())
        self.assertEqual(set(targets.counts(2)), {1})

    def test_bins_are_means_of_the_sorted_draws(self):
        draws = np.random.default_rng(0).permutation(64).astype(float)
        profile = Profile(np.array([0, 1, 10]), np.sort(np.stack([draws + 100, draws, draws / 2]), axis=1))
        b = targets.binned(profile, 11, (0., 1.))
        np.testing.assert_allclose(b[0], np.arange(64).reshape(32, 2).mean(1))
        np.testing.assert_allclose(b[-1], np.arange(64).reshape(32, 2).mean(1) / 2)


class Trees(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.x = rng.normal(size=(60, 4))
        self.y = np.stack([self.x[:, 0] ** 2, self.x[:, 1]], axis=1)

    def assert_same(self, a, b):
        for k in ("feature", "threshold", "left", "right", "offsets", "train_leaves", "counts"):
            np.testing.assert_array_equal(getattr(a, k), getattr(b, k), k)

    def test_a_forest_grown_further_is_the_larger_forest(self):
        grown = Grower(self.x, self.y, 2)
        first = grown.forest(15)
        whole = Grower(self.x, self.y, 2, threads=1).forest(30)
        self.assert_same(grown.forest(30), whole)
        self.assert_same(first, grown.forest(15))

    def test_leaves_are_those_of_the_stored_trees(self):
        f = Grower(self.x, self.y, 5).forest(3)
        for t in range(3):
            np.testing.assert_array_equal(f.leaves(t, self.x), f.train_leaves[t])
            self.assertGreaterEqual(np.unique(f.train_leaves[t], return_counts=True)[1].min(), 5)

    def test_saved_and_loaded(self):
        f = Grower(self.x, self.y, 1).forest(2)
        with tempfile.TemporaryDirectory() as d:
            f.save(Path(d))
            self.assert_same(Forest.load(Path(d)), f)


class Folds(unittest.TestCase):
    def test_copies_stay_together_and_folds_are_even(self):
        groups = ["a", "a", *(f"m{i}" for i in range(8)), *(f"g{i}" for i in range(9))]
        fold = folds.folds(["mqlib"] * 10 + ["generated"] * 9, groups)
        self.assertEqual(fold[0], fold[1])
        self.assertEqual(np.bincount(fold[10:]).tolist(), [3, 3, 3])
        self.assertEqual(sorted(np.bincount(fold[1:10]).tolist()), [3, 3, 3])

    def test_unknown_pool(self):
        with self.assertRaises(ValueError):
            folds.folds(["native"], ["x"])


class Tuning(unittest.TestCase):
    def test_regret_of_the_configuration_with_the_lowest_prediction(self):
        curves = [np.array([[[1.]], [[9.]]]), np.array([[[2.]], [[2.]]])]      # per configuration: two training instances, one query, one deadline
        true = np.array([[[.5], [.3]]])
        self.assertAlmostEqual(tuning.chosen_regret(tuning.predicted(np.array([[1., 0.]]), curves), true)[0, 0], .2)
        self.assertAlmostEqual(tuning.chosen_regret(tuning.predicted(np.array([[.5, .5]]), curves), true)[0, 0], 0)

    def test_iterations_that_fit(self):
        n = tuning.counts(np.array([[100.], [600.]]), np.array([[1.], [1.]]))
        self.assertEqual(n[:, 0, 0].tolist(), [400, 0])

    def test_ties_go_to_the_cheaper_then_the_earlier_trial(self):
        same = np.ones(len(tuning.DEADLINES))
        t = tuning.table([{"trees": 200, "leaf_size": 9}, {"trees": 100, "leaf_size": 1}, {"trees": 100, "leaf_size": 3}, {"trees": 100, "leaf_size": 3}], [same] * 4)
        self.assertEqual(set(t.mean_rank), {2.5})
        self.assertEqual(tuning.choose(t, {"trees": True, "leaf_size": False}).name, 2)


if __name__ == "__main__":
    unittest.main()
