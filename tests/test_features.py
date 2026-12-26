"""The features of small problems, reading a Max-Cut graph, the tables, and the checks of a model's inputs."""
import math
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import scipy.sparse as sp

from qubo_portfolio import paths
from qubo_portfolio.data import instances, tables as reading
from qubo_portfolio.features import columns, tables
from qubo_portfolio.features.extract import PERFORMANCE, extract
from qubo_portfolio.features.problem import Problem
from qubo_portfolio.fitting.timing import fit
from qubo_portfolio.prediction import performance
from qubo_portfolio.prediction.timing import run_inputs


def problem(w: dict[tuple[int, int], float], h: list[float]) -> Problem:
    """w: the coefficient of x_i x_j."""
    Q = np.zeros((len(h), len(h)))
    for (i, j), v in w.items():
        Q[i, j] = Q[j, i] = v / 2
    return Problem(sp.csr_array(Q), np.array(h, float))


TRIANGLE = problem({(0, 1): 2., (1, 2): -4., (0, 2): 2.}, [1., -8., 0., 5.])     # and one variable without couplings


class Extraction(unittest.TestCase):
    def test_every_named_column_and_no_other(self):
        self.assertEqual(set(extract(TRIANGLE)), {*columns.PERFORMANCE, *columns.WITH_LINEAR_TERMS, *columns.HOT_SHARE})
        self.assertEqual(set(extract(TRIANGLE, PERFORMANCE)), set(columns.PERFORMANCE))
        self.assertTrue(all(math.isfinite(v) for v in extract(TRIANGLE).values()))

    def test_values_by_hand(self):
        v = extract(TRIANGLE)
        self.assertEqual((v["qf_log10_n"], v["qf_log10_pairs"], v["qf_density"]), (np.log10(4), np.log10(4), 0.5))
        self.assertAlmostEqual(v["qf_lin_share"], 14 / 22)
        self.assertEqual((v["qf_dom_max"], v["qf_dom_median"]), (8 / 6, 1 / 4))     # |q| / sum |w|: 1/4, 8/6, 0/6
        self.assertAlmostEqual(v["qf_dom_gt1"], 1 / 3)
        self.assertAlmostEqual(v["qf_w_pos_share"], 2 / 3)
        self.assertAlmostEqual(v["qf_w_log_range"], math.log10(2))
        self.assertAlmostEqual(v["qf_ltriv_cq"], -12 / 22)
        self.assertEqual(v["log_n"], math.log(5))                                    # one more node for the linear terms
        self.assertEqual(v["log_m"], math.log(3 + 4))

    def test_a_problem_without_couplings_has_finite_features(self):
        v = extract(problem({}, [1., -2., 0.]), PERFORMANCE)
        self.assertEqual(set(v), set(columns.PERFORMANCE))
        self.assertEqual((v["qf_g1_deg_mean"], v["qf_w_abs_cv"], v["qf_lin_share"], v["qf_ltriv_cq"]), (0, 0, 1, -2 / 3))

    def test_the_form_is_computed_once(self):
        with mock.patch.object(instances, "effective", wraps=instances.effective) as effective:
            extract(problem({(0, 1): 1.}, [0., 1.]))
        self.assertEqual(effective.call_count, 1)

    def test_hot_share_reads_what_the_solver_is_given(self):
        rng = np.random.default_rng(0)
        p = problem({(i, j): float(rng.normal()) for i in range(12) for j in range(i)}, list(rng.normal(size=12)))
        turned = np.r_[1:12, 0]
        given = p.Q[turned][:, turned], p.h[turned]
        own = extract(p, ("hot_share",))
        self.assertTrue(0 < own["hot_share"] < 1)
        self.assertNotEqual(extract(Problem(p.Q, p.h, given), ("hot_share",)), own)
        self.assertEqual(extract(Problem(p.Q, p.h, given), ("size",)), extract(p, ("size",)))
        self.assertEqual(extract(problem({}, [0., 0.]), ("hot_share",)), {"hot_share": 0.})


class Graphs(unittest.TestCase):
    def read(self, text: str):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "raw/instances/mqlib/g.zip"
            file.parent.mkdir(parents=True)
            with zipfile.ZipFile(file, "w") as z:
                z.writestr("g.txt", text)
            return instances.matrix_in_double("mqlib", "g", Path(d)), instances.matrix("mqlib", "g", Path(d))

    def test_the_two_readings_are_one_problem_in_two_orders(self):
        (Q, h), (given_Q, given_h) = self.read("# not the header: 4 3\n4 3\n3 1 0.1\n1 2 -2\n2 4 5\n")
        order = [2, 0, 1, 3]                                       # by first appearance: 3, 1, 2, 4
        np.testing.assert_allclose(Q.toarray()[order][:, order], given_Q.toarray(), rtol=1e-6)
        np.testing.assert_allclose(h[order], given_h, rtol=1e-6)
        self.assertEqual((Q[0, 2], given_Q[0, 1]), (0.2, float(np.float32(0.2))))
        self.assertEqual(h.tolist(), [-2 * (0.1 - 2), -2 * (-2. + 5), -0.2, -10])

    def test_an_edge_without_a_weight_counts_one(self):
        (Q, _), _ = self.read("3 2\n1 2\n2 3\n")
        self.assertEqual((Q[0, 1], Q[1, 2]), (2, 2))

    def test_a_damaged_graph_stops(self):
        for text in ("3 3\n1 2 1\n2 3 1\n", "3 2\n1 2 1\n2 1 1\n", "3 2\n1 1 1\n2 3 1\n"):    # too few edges, a repeated pair, a loop
            with self.assertRaises(ValueError):
                self.read(text)


class Tables(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.folder = Path(scratch.name)
        of = {("generated", "nqa_1"): extract(TRIANGLE), ("mqlib", "g1"): extract(TRIANGLE, (*PERFORMANCE, "hot_share")),
              ("mqlib", "g2"): extract(TRIANGLE, ("hot_share",))}
        for name, text in tables.tables(of).items():
            (self.folder / name).parent.mkdir(parents=True, exist_ok=True)
            (self.folder / name).write_text(text)
        self.values = of["generated", "nqa_1"]

    def test_digits(self):
        f = performance.quality_features(["nqa_1", "g1"], ["generated", "mqlib"], features=self.folder)
        self.assertEqual(f.loc["g1", list(columns.PERFORMANCE)].to_list(), [self.values[c] for c in columns.PERFORMANCE])
        metrics = pd.read_csv(self.folder / "graph_metrics/generated.csv").iloc[0]
        self.assertEqual((metrics.log_n, metrics.density), (1.60944, 2 * 7 / (5 * 4)))
        share = pd.read_csv(self.folder / "hot_share/hot_share.csv", index_col="key").hot_share
        self.assertEqual(list(share.index), ["mqlib:g1", "mqlib:g2", "native_set_a_n1000:nqa_1"])
        self.assertEqual(share["mqlib:g2"], float("%.10g" % self.values["hot_share"]))

    def test_an_instance_without_features_stops(self):
        with self.assertRaisesRegex(ValueError, "g2"):
            performance.quality_features(["g1", "g2"], ["mqlib", "mqlib"], features=self.folder)

    def test_an_instance_twice_stops(self):
        table = self.folder / "qubo/mqlib.csv"
        table.write_text(table.read_text() + table.read_text().splitlines()[1] + "\n")
        with self.assertRaisesRegex(ValueError, "g1 occurs twice"):
            performance.quality_features(["g1"], ["mqlib"], features=self.folder)

    def test_the_given_folder_is_the_one_read(self):
        self.assertEqual(paths.feature_table(paths.HOT_SHARE, self.folder), self.folder / "hot_share/hot_share.csv")
        self.assertEqual(paths.feature_table(paths.HOT_SHARE), paths.HOT_SHARE)
        self.assertEqual(paths.feature_table(paths.HOT_SHARE, data=self.folder), self.folder / "processed/features/hot_share/hot_share.csv")

    def test_missing_files_stop_before_anything_is_computed(self):
        with mock.patch.object(tables, "needed", return_value={"no_such_graph": "mqlib"}), self.assertRaisesRegex(SystemExit, "--training"):
            tables.jobs(paths.INSTANCES)
        with mock.patch.object(tables, "needed", return_value={"nqa_x": "generated"}), self.assertRaisesRegex(SystemExit, "generated"):
            tables.jobs(self.folder)

    def test_another_instance_than_the_settings_tables_stops(self):
        np.savez(self.folder / "x.npz", Q_data=np.ones(2), Q_indices=np.array([1, 0]), Q_indptr=np.array([0, 1, 2]), Q_shape=np.array([2, 2]), h=np.zeros(2))
        digest = instances.content_sha256(*instances.matrix("generated", "x", generated=self.folder))
        self.assertIn("log_n", tables.of_instance(tables.Job("generated", "x", False, self.folder, digest)))
        with self.assertRaisesRegex(ValueError, "x: not the instance"):
            tables.of_instance(tables.Job("generated", "x", False, self.folder, "0" * 64))


class RequiredInputs(unittest.TestCase):
    """Three graphs measured on a solver; the features table lacks hot_share of the last."""
    def setUp(self):
        n = np.array([10, 20, 30])
        self.rows = pd.DataFrame(dict(instance=["a", "b", "c"], key=["mqlib:a", "mqlib:b", "mqlib:c"], encoding="csr", n=n, m=n, nnz=2 * n,
                                      density=0.1, num_samples=1024))
        self.features = pd.DataFrame(dict(clust_mean=[.1, .2, .3], hot_share=[.1, .2, np.nan], fpga_n_pad=np.nan))
        self.sa, self.bsb = (next(s for s in fit.RUN_FITS if s.configuration == c) for c in ("SA/CPU", "bSB/CPU"))

    def test_only_the_model_that_reads_the_missing_value_stops(self):
        with self.assertRaisesRegex(ValueError, "SA/CPU s: 1 of 3 .* c has no finite hot_share"):
            fit.require_inputs(self.sa, "s", self.rows, self.features, ("log_n", "clust_mean", "hot_share"))
        fit.require_inputs(self.sa, "F", self.rows, self.features, ("log_n", "clust_mean"))
        fit.require_inputs(self.bsb, "s", self.rows, self.features, ("log_n", "clust_mean"))

    def test_a_row_twice_and_no_rows_stop(self):
        for rows in (pd.concat([self.rows, self.rows.iloc[:1]]), self.rows.iloc[:0]):
            with self.assertRaises(ValueError):
                fit.require_inputs(self.bsb, "s", rows, self.features, ("clust_mean",))

    def test_infinite_and_absent(self):
        with self.assertRaisesRegex(ValueError, "b has no finite x"):
            reading.require_finite(pd.DataFrame({"x": [1., np.inf]}), ["x"], ["a", "b"], "a model")
        with self.assertRaisesRegex(ValueError, "no column y"):
            reading.require_finite(pd.DataFrame({"x": [1.]}), ["y"], ["a"], "a model")

    def test_a_prediction_stops_too(self):
        target = mock.Mock(columns=("log_n", "hot_share"))
        model = mock.Mock(spec=run_inputs.TimingModel, F=target, s=target)
        with mock.patch.object(run_inputs, "run_features", return_value=self.features), self.assertRaisesRegex(ValueError, "SA/CPU"):
            run_inputs.run_predict({"SA/CPU": model}, ["SA/CPU"], ["a", "b", "c"], ["mqlib"] * 3)


if __name__ == "__main__":
    unittest.main()
