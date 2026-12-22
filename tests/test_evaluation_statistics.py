"""Weighting, bootstraps and one-sided tests on hand-calculated cases; the bootstraps against direct loops and against
transcriptions of the paper's routines."""
import unittest

import numpy as np
import pandas as pd

from qubo_portfolio.evaluation.statistics import bootstrap as bs
from qubo_portfolio.evaluation.statistics import bootstrap_as_run as asrun
from qubo_portfolio.evaluation.statistics import inference
from qubo_portfolio.evaluation.statistics import weighting as wt


def series(cells):
    """cells: {(layout, deadline_ms): [values by batch]} -> Series on (layout, deadline_ms, batch), sorted."""
    idx, val = [], []
    for (lay, t), vs in cells.items():
        for b, v in enumerate(vs):
            idx.append((lay, t, b))
            val.append(v)
    return pd.Series(val, index=pd.MultiIndex.from_tuples(idx, names=["layout", "deadline_ms", "batch"]), dtype=float).sort_index()


UNEQUAL = series({("A", 500): [1.0, 3.0], ("B", 500): [0.0, 0.0, 0.0, 4.0]})


class Weighting(unittest.TestCase):
    def test_layout_mean_unequal_layouts(self):
        self.assertEqual(wt.layout_mean(UNEQUAL).loc[500], 1.5)
        self.assertAlmostEqual(UNEQUAL.mean(), 8 / 6)
        w = wt.weights(UNEQUAL)
        np.testing.assert_allclose(w.to_numpy(), [.25, .25, .125, .125, .125, .125])
        self.assertAlmostEqual(float((w * UNEQUAL).sum()), 1.5)

    def test_moments(self):
        m = wt.moments(UNEQUAL).loc[500]
        self.assertEqual(m["second"], (5.0 + 4.0) / 2)
        self.assertEqual(m["variance"], 4.5 - 2.25)
        self.assertEqual(m["sd"], 1.5)

    def test_clip_and_signed(self):
        x = series({("A", 500): [-0.2, 0.4]})
        self.assertEqual(wt.layout_mean(wt.clip(x)).loc[500], 0.2)
        self.assertAlmostEqual(wt.layout_mean(x).loc[500], 0.1)

    def test_strict_thresholds(self):
        x = series({("A", 500): [0.1, np.nextafter(0.1, 1), 0.3 - 0.2, -0.1], ("B", 500): [0.2, 0.0]})
        self.assertEqual(wt.share_above(x, .1).loc[500], (1 / 4 + 1 / 2) / 2)
        self.assertEqual(wt.pooled_share_above(x, .1).loc[500], 2 / 6)
        self.assertEqual(wt.share_above(-x, .1).loc[500], 0.0)
        self.assertEqual(wt.share_above(-x, .0999).loc[500], (1 / 4) / 2)

    def test_equal_shift_keeps_difference(self):
        a = series({("A", 500): [0.3, 0.7], ("B", 500): [0.1, 0.2, 0.4]})
        b = a / 2
        d0 = wt.layout_mean(a - b)
        d1 = wt.layout_mean((a + 0.25) - (b + 0.25))
        self.assertAlmostEqual(float(d0.iloc[0]), float(d1.iloc[0]), places=15)

    def test_relative_reduction_zero_denominator(self):
        r = wt.relative_reduction(pd.Series([0.1, 0.0]), pd.Series([0.2, 0.0]))
        self.assertEqual(r.iloc[0], 0.5)
        self.assertTrue(np.isnan(r.iloc[1]))

    def test_quantiles_and_tails(self):
        x = series({("A", 500): [0.0, 1.0, 2.0], ("B", 500): [3.0, 4.0]})
        self.assertEqual(wt.pooled_quantile(x, .5).loc[500], 2.0)
        self.assertEqual(wt.pooled_quantile(x, .9).loc[500], np.percentile([0, 1, 2, 3, 4], 90))
        self.assertEqual(wt.worst_share(series({("A", 500): list(range(1, 101))}), .01).loc[500], 100 / 5050)
        self.assertEqual(wt.cells_lower(x, x + 1), 2)

    def test_tail_curve(self):
        d = series({("A", 500): [0.5, 0.001, 2.0], ("B", 500): [0.5, -1.0]})
        x, y = wt.tail_curve(d)
        np.testing.assert_array_equal(x, [0.001, 0.5, 2.0])
        np.testing.assert_allclose(y, [100 * (1 / 6 + 1 / 4 + 1 / 6), 100 / 6, 0.0])


def paper_cluster_interval(d, c, lays, B=2000):
    """sim_numbers.cluster_interval as written in the parent repository."""
    rng = np.random.default_rng(0)
    code, u = pd.factorize(c)
    lay = d.index.get_level_values('layout')
    S, N = np.zeros((len(u), len(lays))), np.zeros((len(u), len(lays)))
    li = np.array([lays.index(x) for x in lay])
    np.add.at(S, (code, li), d.to_numpy())
    np.add.at(N, (code, li), 1)
    m = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), B)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.nanpercentile(np.nanmean(m @ S / (m @ N), axis=1), [2.5, 97.5])


def fixture(seed=0):
    rng = np.random.default_rng(seed)
    cells = {(lay, 500): list(rng.normal(0.05, 0.3, n)) for lay, n in (("cpu_gpu", 30), ("cpu_gpu_strix", 20), ("cpu_strix", 30))}
    d = series(cells)
    fam = pd.Series(rng.choice([f"f{k:02d}" for k in range(12, 0, -1)], len(d)), index=d.index)
    return d, fam


class Bootstraps(unittest.TestCase):
    LAYS = ["cpu_gpu", "cpu_strix", "cpu_gpu_strix"]

    def test_cluster_against_loop(self):
        d, fam = fixture()
        draws = bs.cluster_draws(d, fam, self.LAYS, np.random.default_rng(5), rounds=50)
        rng = np.random.default_rng(5)
        names = sorted(set(fam))
        m = rng.multinomial(len(names), [1 / len(names)] * len(names), 50)
        for r in range(50):
            per = []
            for lay in self.LAYS:
                w = np.array([m[r, names.index(f)] for f in fam.xs(lay, level="layout")])
                v = d.xs(lay, level="layout").to_numpy()
                if w.sum():
                    per.append((w * v).sum() / w.sum())
            self.assertAlmostEqual(draws[r], np.mean(per), places=12)

    def test_within_layout_against_loop(self):
        d, _ = fixture()
        ds = bs.by_layout(d, self.LAYS)
        draws = bs.within_layout_draws(ds, np.random.default_rng(2), rounds=20)
        rng = np.random.default_rng(2)
        idx = [rng.integers(0, len(e), (20, len(e))) for e in ds]
        for r in range(20):
            self.assertAlmostEqual(draws[r], np.mean([e[i[r]].mean() for e, i in zip(ds, idx)]), places=13)

    def test_shared_batches(self):
        d, _ = fixture()
        d2 = pd.concat([d, d.xs("cpu_gpu", level="layout", drop_level=False).rename(index={"cpu_gpu": "cpu_fpga"})]).sort_index()
        lays = [*self.LAYS, "cpu_fpga"]
        sizes = {"cpu_gpu": 2, "cpu_fpga": 2, "cpu_strix": 2, "cpu_gpu_strix": 3}
        draws = bs.shared_batch_draws(d2, sizes, lays, np.random.default_rng(1), rounds=30)
        rng = np.random.default_rng(1)
        i2, i3 = rng.integers(0, 30, (30, 30)), rng.integers(0, 20, (30, 20))
        v = {lay: d2.xs(lay, level="layout").to_numpy() for lay in lays}
        want = (v["cpu_gpu"][i2].mean(1) + v["cpu_strix"][i2].mean(1) + v["cpu_gpu_strix"][i3].mean(1) + v["cpu_fpga"][i2].mean(1)) / 4
        np.testing.assert_allclose(draws, want, rtol=0, atol=1e-15)

    def test_self_comparison_zero_drift(self):
        d, fam = fixture()
        for draws in (bs.cluster_draws(d - d, fam, self.LAYS, np.random.default_rng(0)),
                      bs.within_layout_draws(bs.by_layout(d - d, self.LAYS), np.random.default_rng(0)),
                      bs.cluster_draws(d, fam, self.LAYS, np.random.default_rng(0)) - bs.cluster_draws(d, fam, self.LAYS, np.random.default_rng(0))):
            self.assertEqual(bs.interval(draws), (0.0, 0.0))

    def test_drift_is_difference_of_paired_draws(self):
        d, fam = fixture()
        e = d * 1.3 - 0.01
        a = bs.cluster_draws(e - d, fam, self.LAYS, np.random.default_rng(4))
        b = bs.cluster_draws(e, fam, self.LAYS, np.random.default_rng(4)) - bs.cluster_draws(d, fam, self.LAYS, np.random.default_rng(4))
        np.testing.assert_allclose(a, b, atol=1e-14)

    def test_as_run_cluster_equals_the_paper(self):
        d, fam = fixture(3)
        self.assertEqual(asrun.cluster_interval(d, fam, self.LAYS), tuple(paper_cluster_interval(d, fam, self.LAYS)))

    def test_as_run_differs_from_plain_only_by_enumeration(self):
        d, fam = fixture(3)
        first = list(pd.unique(fam.to_numpy()))
        recode = fam.map({f: chr(ord("a") + first.index(f)) for f in first})
        self.assertEqual(asrun.cluster_interval(d, fam, self.LAYS), bs.interval(bs.cluster_draws(d, recode, self.LAYS, np.random.default_rng(0))))

    def test_more_jobs_generator(self):
        rng = asrun.more_jobs_generator([333, 222, 166])
        ref = np.random.default_rng(0)
        for n in [333] * 5 + [222] * 5 + [166] * 5:
            ref.choice(n, 12, replace=False)
        self.assertEqual(rng.integers(0, 10 ** 9), ref.integers(0, 10 ** 9))
        self.assertNotEqual(asrun.more_jobs_generator([333, 222, 166]).integers(0, 10 ** 9), np.random.default_rng(0).integers(0, 10 ** 9))

    def test_sequential_consumes_one_generator(self):
        a, b = [np.arange(5.0), np.arange(3.0)], [np.ones(4)]
        one = asrun.sequential_intervals([a, b], np.random.default_rng(0), 100)
        rng = np.random.default_rng(0)
        bs.within_layout_draws(a, rng, 100)
        second = np.quantile(bs.within_layout_draws(b, rng, 100), [.025, .975])
        self.assertEqual(one[1], tuple(second))


class Inference(unittest.TestCase):
    def test_p_value(self):
        self.assertEqual(inference.p_one_sided(np.array([-1.0, 0.0, 1.0, 2.0])), 3 / 5)
        self.assertEqual(inference.p_one_sided(np.array([1.0, 2.0, np.nan])), 1 / 3)
        with self.assertRaises(ValueError):
            inference.p_one_sided(np.array([np.nan]))

    def test_holm(self):
        adj, rej = inference.holm([0.01, 0.04, 0.03, 0.2])
        np.testing.assert_allclose(adj, [0.04, 0.09, 0.09, 0.2])
        self.assertEqual(list(rej), [True, False, False, False])
        adj, _ = inference.holm([0.5, 0.6])
        np.testing.assert_allclose(adj, [1.0, 1.0])

    def test_intersection_union(self):
        self.assertEqual(inference.intersection_union([0.01, 0.04]), (0.04, True))
        self.assertEqual(inference.intersection_union([0.01, 0.06]), (0.06, False))


if __name__ == "__main__":
    unittest.main()
