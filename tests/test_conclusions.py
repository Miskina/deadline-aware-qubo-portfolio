"""The conclusion tests on made-up batch losses whose answer is known."""
import unittest

import numpy as np
import pandas as pd

from qubo_portfolio.evaluation.conclusions import claims, report, spread, tests
from qubo_portfolio.evaluation.statistics import weighting

LAYOUTS = {"cpu_gpu": 2, "cpu_gpu_strix": 3, "cpu_gpu_strix_fpga": 4}
DEADLINES = (500, 1000, 2000, 3000, 5000)


def series(value, jobs=240, per_device=1):
    """value(rng, deadline, batches) -> the differences of a layout's batches."""
    rng, out = np.random.default_rng(7), {}
    for x, k in LAYOUTS.items():
        n = jobs // (k * per_device)
        for B in DEADLINES:
            out.update({(x, B, b): v for b, v in enumerate(value(rng, B, n))})
    s = pd.Series(out)
    s.index.names = ["layout", "deadline_ms", "batch"]
    return s


class AboveZero(unittest.TestCase):
    def test_clear_effect_passes_no_effect_does_not(self):
        d = series(lambda rng, B, n: rng.normal(1.0 if B >= 1000 else 0.0, .5, n))
        t = tests.above_zero(d, tests.by_groups(tests.blocks(d.index, 1, 24)))
        self.assertEqual(t.passes.tolist(), [False, True, True, True, True])

    def test_opposite_effect_does_not_pass(self):
        d = series(lambda rng, B, n: rng.normal(-1.0, .5, n))
        t = tests.above_zero(d, tests.by_batches)
        self.assertFalse(t.passes.any())
        self.assertTrue(t.against.all())

    def test_no_effect_is_unclear(self):
        d = series(lambda rng, B, n: rng.normal(0, .5, n))
        self.assertEqual(set(claims.Comparison("x", tests.above_zero(d, tests.by_batches)).verdicts().values()), {"unclear"})


class Together(unittest.TestCase):
    def test_holm_counts_every_test(self):
        d = series(lambda rng, B, n: rng.normal(.12, .5, n))
        draw = tests.by_groups(tests.blocks(d.index, 1, 24))
        alone, both = tests.above_zero(d, draw), tests.above_zero_together({"a": d, "b": -d}, draw)
        self.assertTrue((both["a"]["mean"] == alone["mean"]).all() and (both["a"].low == alone.low).all())
        self.assertTrue((both["a"].p >= alone.p).all() and (both["a"].p > alone.p).any())
        self.assertFalse(both["b"].passes.any())


class AtLeast(unittest.TestCase):
    def test_ratio_and_its_lower_end(self):
        x = series(lambda rng, B, n: (rng.random(n) < .3).astype(float))
        draw = tests.by_groups(tests.blocks(x.index, 1, 24))
        same = tests.at_least(x, x, draw, .9)
        self.assertTrue((same.to_numpy() == 1).all())
        half = tests.at_least(x * (np.arange(len(x)) % 2), x, draw, .9)
        self.assertTrue((half.at_least < half.ratio).all() and (half.at_least > 0).all())


class Changed(unittest.TestCase):
    def test_strictly_beyond_the_threshold(self):
        t = pd.DataFrame({claims.WATER_FILLING: [1.0, 1.0, 1.0, 1.0], claims.CHOSEN: [.5, .75, 1.25, 1.5]})
        better, worse = claims.changed(t, claims.CHOSEN, .25)
        self.assertEqual((better.tolist(), worse.tolist()), ([1, 0, 0, 0], [0, 0, 0, 1]))


class WithinMargin(unittest.TestCase):
    def test_small_difference_passes_large_and_uncertain_do_not(self):
        spread = {500: (0, .01), 1000: (.2, .01), 2000: (-.2, .01), 3000: (0, 5), 5000: (.02, .01)}
        d = series(lambda rng, B, n: rng.normal(*spread[B], n))
        t = tests.within_margin(d, tests.by_batches, .05)
        self.assertEqual(t.passes.tolist(), [True, False, False, False, True])
        self.assertEqual(t.against.tolist(), [False, True, True, False, False])


class Blocks(unittest.TestCase):
    def test_a_block_holds_the_same_jobs_in_every_layout(self):
        g = tests.blocks(series(lambda rng, B, n: np.zeros(n)).index, 1, 24)
        for x, k in LAYOUTS.items():
            self.assertEqual((g.xs((x, 500)) == 1).sum(), 24 // k)
            self.assertEqual(g.xs((x, 500)).loc[24 // k], 1)

    def test_batches_that_do_not_fit_are_refused(self):
        with self.assertRaises(ValueError):
            tests.blocks(series(lambda rng, B, n: np.zeros(n)).index, 1, 10)


class Growth(unittest.TestCase):
    def test_the_two_batches_with_the_same_jobs(self):
        single = series(lambda rng, B, n: np.where(np.arange(n) % 2 == 0, 1.0, 3.0))
        double = series(lambda rng, B, n: np.full(n, 5.0), per_device=2)
        self.assertTrue((claims.growth(single, double) == 3.0).all())

    def test_a_missing_batch_is_refused(self):
        single = series(lambda rng, B, n: np.ones(n))
        with self.assertRaises(ValueError):
            claims.growth(single.drop(("cpu_gpu", 500, 3)), series(lambda rng, B, n: np.ones(n), per_device=2))


class Spread(unittest.TestCase):
    def setUp(self):
        self.wide = series(lambda rng, B, n: rng.normal(1, 2 if B >= 1000 else 1, n))
        self.narrow = series(lambda rng, B, n: rng.normal(1, 1, n) + rng.normal(0, .01, n))
        self.groups = tests.blocks(self.wide.index, 1, 24)

    def test_smaller_spread_passes_equal_does_not(self):
        t = spread.smaller(self.wide, self.narrow, self.groups, spread.standard_deviation)
        self.assertEqual(t.passes.tolist(), [False, True, True, True, True])
        self.assertFalse(spread.smaller(self.narrow, self.wide, self.groups, spread.standard_deviation).passes.any())

    def test_statistics_against_plain_ones(self):
        x = self.wide.xs(1000, level="deadline_ms", drop_level=False)
        names, group = np.unique(self.groups.reindex(x.index), return_inverse=True)
        once = np.ones((1, len(names)), int)
        self.assertAlmostEqual(spread.standard_deviation(x, group, once)[0], weighting.moments(x).sd.iloc[0])
        counts = np.random.default_rng(1).multinomial(len(names), np.full(len(names), 1 / len(names)), 20)
        for c, got in zip(counts, spread.percentile_99(x, group, counts)):
            self.assertAlmostEqual(got, np.quantile(np.repeat(x.to_numpy(), c[group]), .99))
        self.assertAlmostEqual(spread.percentile_99(x, group, once)[0], weighting.pooled_quantile(x, .99).iloc[0])


class Claimed(unittest.TestCase):
    def test_the_report_names_the_claimed_deadlines(self):
        table = pd.DataFrame({"mean": 1., "low": 0., "high": 2., "p": .5, "p_alone": .5, "passes": [False, True, True, True, False], "against": [False] * 4 + [True]}, index=pd.Index(DEADLINES, name="deadline_ms"))

        def label(c):
            return report.text([claims.Conclusion("t", [], [c])]).split("[")[1].split("]")[0]
        self.assertEqual(label(claims.Comparison("x", table)), "supported at 1, 2, 3 s; unclear at 0.5 s; against at 5 s")
        self.assertEqual(label(claims.Comparison("x", table, DEADLINES[1:4])), "supported at 1, 2, 3 s")
        self.assertEqual(label(claims.Comparison("x", table.assign(passes=True, against=False))), "supported at every deadline")
        with self.assertRaises(KeyError):
            label(claims.Comparison("x", table.iloc[1:]))


if __name__ == "__main__":
    unittest.main()
