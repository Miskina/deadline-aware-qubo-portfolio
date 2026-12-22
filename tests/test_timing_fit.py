"""The timing fit on constructed inputs (design note 17): reading the three kinds of measurement run, the first-listed rule, the
splits, the base runs' order, the linear base, folds, paired errors and their q90, fingerprints, saving with a manifest, the
integrity and feature checks on load."""
import hashlib
import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np
import pandas as pd

from qubo_portfolio import paths
from qubo_portfolio.data import archives
from qubo_portfolio.fitting.timing import calibrate, fit
from qubo_portfolio.fitting.timing import training_data as td
from qubo_portfolio.prediction.timing import store

SB_HEAD = "key,kind,n,m,density,encoding,variant,num_samples,num_steps,repeat,timestamp,call_s,F_s,s_ms,half_split"


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


class Runs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = Path(self.tmp.name)
        a = [SB_HEAD,
             "mqlib:g1,mqlib,10,20,0.44,sparse,ballistic,1024,100,0,0,0,0.002,1.0,0",
             "mqlib:g1,mqlib,10,20,0.44,sparse,ballistic,1024,100,1,0,0,0.004,3.0,0",
             "mqlib:g1,mqlib,10,20,0.44,sparse,ballistic,1024,100,2,0,0,0.003,2.0,0",
             "mqlib:g1,mqlib,10,20,0.44,sparse,ballistic,1024,300,0,0,0,9.0,9.0,0",
             "mqlib:g1,mqlib,10,20,0.44,sparse,discrete,1024,100,0,0,0,7.0,7.0,0",
             "mqlib:g2,mqlib,10,40,0.89,sparse,ballistic,1024,100,0,0,0,0.001,5.0,0"]
        b = [SB_HEAD, "mqlib:g1,mqlib,10,20,0.44,sparse,ballistic,1024,100,0,0,0,0.5,50.0,0",
             "native_set_a_n1000:x1,native_set_a_n1000,10,30,0.67,dense,ballistic,1024,100,0,0,0,0.006,4.0,0"]
        write(self.data / "raw/a/trials.csv", "\n".join(a) + "\n")
        write(self.data / "raw/b/trials.csv", "\n".join(b) + "\n")
        sa = ["fname,n,m,density,layout,num_samples,num_sweeps,repeat,elapsed_seconds,native_wall_seconds,"
              "initialization_seconds_sum,workers",
              "g3.zip,20,30,0.16,csr,1024,100,0,0.5,0.4,0.08,8"]
        write(self.data / "raw/sa/mqlib/trials.csv", "\n".join(sa) + "\n")
        fitcsv = ["key,kind,registry_configuration,n,m,density,encoding,steps,F_direct_ms,s_direct_ms",
                  "mqlib:g1,mqlib,bSB/CUDA,10,20,0.44,sparse,1000,1.25,0.5",
                  "mqlib:g1,mqlib,SA/CPU,10,20,0.44,csr,1000,2.0,0.1"]
        write(self.data / "raw/srv/fit.csv", "\n".join(fitcsv) + "\n")

    def tearDown(self):
        self.tmp.cleanup()

    def test_sb_medians_steps_and_production(self):
        c = td.read_run("raw/a", "bSB/CPU", 100, self.data)
        g1 = c[c.key == "mqlib:g1"].iloc[0]
        self.assertEqual((g1.F_ms, g1.s_ms, g1.steps), (1000 * 0.003, 2.0, 100))   # median over repeats; 300 steps dropped
        self.assertTrue(g1.production)                                            # density <= 0.5 and sparse
        self.assertFalse(c[c.key == "mqlib:g2"].iloc[0].production)               # density > 0.5 but sparse
        self.assertEqual(len(td.read_run("raw/a", "bSB/CPU", None, self.data)), 3)
        self.assertEqual(td.read_run("raw/a", "dSB/CPU", 100, self.data).s_ms.tolist(), [7.0])

    def test_first_listed_run_wins(self):
        ab = td.measurements(["raw/a", "raw/b"], "bSB/CPU", 100, self.data)
        ba = td.measurements(["raw/b", "raw/a"], "bSB/CPU", 100, self.data)
        self.assertEqual(ab.set_index("key").s_ms["mqlib:g1"], 2.0)
        self.assertEqual(ba.set_index("key").s_ms["mqlib:g1"], 50.0)
        self.assertEqual(list(ab.key), sorted(ab.key))
        x = ab[ab.key.str.startswith("native")].iloc[0]
        self.assertEqual((x.pool, x.instance, x.layout), ("generated", "x1", "full"))

    def test_sa_trial_formula(self):
        c = td.read_run("raw/sa/mqlib", "SA/CPU", 100, self.data).iloc[0]
        self.assertEqual(c.key, "mqlib:g3")
        self.assertEqual(c.F_ms, 1000 * ((0.5 - 0.4) + 0.08 / 8))
        self.assertEqual(c.s_ms, 1000 * (0.4 - 0.08 / 8) / 100 * 1024 / 1024)
        self.assertEqual(c.nnz, 60)

    def test_server_rows(self):
        c = td.read_run("raw/srv", "bSB/CUDA", None, self.data)
        self.assertEqual((len(c), c.F_ms[0], c.s_ms[0], c.layout[0], c.steps[0]), (1, 1.25, 0.5, "sparse", 1000))

    def test_splits_and_twins(self):
        s = paths.within(self.data, td.SPLITS_MAXCUT)
        write(s / "train.txt", "g1\ng2\n")
        write(s / "valid.txt", "g3\n")
        write(s / "test.txt", "")
        write(s / "duplicate_graphs.csv", "group,instance,split,exclude_from_train\n0,g2,train,1\n0,g3,valid,0\n1,g1,train,0\n")
        g = paths.within(self.data, td.SPLITS_GENERATED)
        for name, text in (("train", "x1\n"), ("valid", ""), ("test", "")):
            write(g / f"{name}.txt", text)
        got = td.split_of(["mqlib:g1", "mqlib:g2", "mqlib:g3", "native_set_a_n1000:x1", "synthetic:s1", "mqlib:zz"], self.data)
        self.assertEqual(list(got), ["train", "train_twin", "valid", "train", "unsplit", "unsplit"])

    def test_model_columns(self):
        table = ["a", "log_n", "deg_cv", "hot_share", "b"]
        self.assertEqual(td.model_columns(table, ("deg_cv",), "F"), td.ENGINEERED + ("log_runs", "a", "deg_cv", "b"))
        self.assertEqual(td.model_columns(table, ("hot_share",), "s"), td.ENGINEERED + ("a", "hot_share", "b"))


class LinearAndMargins(unittest.TestCase):
    def test_linear_fit_recovers_exact_coefficients(self):
        rng = np.random.default_rng(0)
        n = rng.integers(20, 500, 60).astype(float)
        dense = np.arange(60) % 3 == 0
        nnz = np.where(dense, n * (n - 1) * 0.8, rng.integers(10, 2000, 60).astype(float))
        coef = np.array([0.5, 0.01, 0.002, 1.0, 0.02, 3e-5])
        y = np.where(dense, coef[3] + coef[4] * n + coef[5] * n ** 2, coef[0] + coef[1] * n + coef[2] * nnz)
        rows = pd.DataFrame(dict(n=n, nnz=nnz, encoding=np.where(dense, "dense", "sparse"), s_ms=y))
        np.testing.assert_allclose(fit.linear_fit(rows, "s"), coef, rtol=1e-9)
        p = fit.linear_params(fit.linear_fit(rows, "s"))
        np.testing.assert_allclose(np.exp(fit.base_log(p, "s", rows.assign(layout="sparse"))), y, rtol=1e-9)   # reads the encoding

    def test_folds(self):
        keys = ["mqlib:g1", "native_set_a_n1000:x1"]
        want = [int(hashlib.sha256(k.encode()).hexdigest(), 16) % 5 for k in keys]
        self.assertEqual(list(calibrate.fold_of(keys)), want)

    def test_paired_errors_and_q90(self):
        rng = np.random.default_rng(1)
        k = [f"mqlib:g{i}" for i in range(50)]
        F = pd.DataFrame(dict(key=k, encoding="sparse", n=10, density=0.5, measured=rng.uniform(1, 2, 50), predicted=1.5))
        s = F.assign(measured=rng.uniform(1, 2, 50), predicted=1.2).iloc[1:]   # one instance without s
        e = calibrate.log_errors(F, s)
        self.assertEqual(len(e), 49)
        want = np.quantile(np.log(F.measured.to_numpy()[1:] / 1.5), 0.9)
        self.assertAlmostEqual(calibrate.q90(e)["F"], want, places=15)


class Fingerprints(unittest.TestCase):
    def test_matrix_hash_sees_one_ulp_and_column_order(self):
        X = np.arange(12, dtype=float).reshape(4, 3) / 7
        h = fit.matrix_sha256(X, ["a", "b", "c"])
        Y = X.copy()
        Y[2, 1] = np.nextafter(Y[2, 1], 2.0)
        self.assertNotEqual(h, fit.matrix_sha256(Y, ["a", "b", "c"]))
        self.assertNotEqual(h, fit.matrix_sha256(X, ["a", "c", "b"]))
        self.assertEqual(h, fit.matrix_sha256(X.copy(), ["a", "b", "c"]))

    def test_keys_hash_sees_order(self):
        r = pd.DataFrame(dict(key=["a", "b"], encoding=["sparse", "dense"]))
        self.assertNotEqual(fit.keys_sha256(r), fit.keys_sha256(r.iloc[::-1]))


def tiny_fit(rng, threads=1):
    """A linear_own configuration fitted on 60 constructed rows with a constructed feature set."""
    n = rng.integers(20, 400, 60)
    m = n * 3
    rows = pd.DataFrame(dict(key=[f"mqlib:g{i}" for i in range(60)], encoding="sparse", n=n, m=m, nnz=2 * m,
                             density=2 * m / (n * (n - 1)), num_samples=1024, layout="csr",
                             F_ms=0.5 + 0.01 * n * rng.uniform(0.9, 1.1, 60), s_ms=0.002 * n * rng.uniform(0.9, 1.1, 60)))
    feats = pd.DataFrame(dict(g=rng.normal(size=60), deg_cv=rng.uniform(size=60)))
    feats.attrs["feature_set"] = "constructed"
    targets, folds = {}, {}
    spec = fit.FitSpec("tabu/CPU", "tabu", "m1_cpu", "timing_m1", "tabu/CPU", None, fit.TargetSpec("linear_own", ("deg_cv",)),
                       fit.TargetSpec("linear_own", ("deg_cv",)))
    for t in ("F", "s"):
        cols = td.model_columns(list(feats.columns), ("deg_cv",), t)
        base = fit.linear_params(fit.linear_fit(rows, t))
        p = fit.Prepared(rows, feats, cols, base, rows)
        f = fit.Fitted(p, fit.correction(rows, feats, cols, base, t, threads))
        targets[t] = (f.booster, base, cols)
        folds[t] = calibrate.out_of_fold(spec, t, f, threads)
    return spec, rows, feats, targets, folds


class SaveAndLoad(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.spec, self.rows, self.feats, self.targets, self.folds = tiny_fit(np.random.default_rng(2))
        q = calibrate.q90(calibrate.log_errors(self.folds["F"], self.folds["s"]))
        record = dict(kind="fit", configuration="tabu/CPU",
                      inputs=dict(description=None, units=[], feature_set=dict(name="constructed", columns=["g", "deg_cv"])))
        self.folder = self.root / "tabu" / "m1_cpu"
        store.save(self.folder, "tabu/CPU", self.targets, q, record)
        self.q = q

    def tearDown(self):
        self.tmp.cleanup()

    def test_round_trip_and_margins(self):
        m = store.load_models(self.root)["tabu/CPU"]
        self.assertIsInstance(m, store.CheckedModel)
        F, s = m.predict(td.frame(self.rows[["n", "m"]]), self.feats)
        booster, base, cols = self.targets["F"]
        np.testing.assert_array_equal(F, fit.predict(booster, base, cols, "F", self.rows, self.feats))
        mj = json.loads((self.folder / "margins.json").read_text())
        self.assertEqual(mj["log_error_full"], self.q)
        self.assertEqual(mj["log_error"]["F"], float("%.6g" % self.q["F"]))
        self.assertEqual(store.verify(self.folder), [])
        self.assertEqual(store.inputs_current(self.folder), [])

    def test_out_of_fold_refits_without_the_fold(self):
        t, rows, feats = "s", self.rows, self.feats
        fold = calibrate.fold_of(list(rows.key))
        tr = fold != 0
        sub = {k: td.frame(x[mask]).reset_index(drop=True) for k, x, mask in
               (("rows", rows, tr), ("feats", feats, tr), ("rows_te", rows, ~tr), ("feats_te", feats, ~tr))}
        base = fit.linear_params(fit.linear_fit(sub["rows"], t))
        cols = self.targets[t][2]
        b = fit.correction(sub["rows"], sub["feats"], cols, base, t, 1)
        want = fit.predict(b, base, cols, t, sub["rows_te"], sub["feats_te"])
        np.testing.assert_array_equal(self.folds[t].predicted.to_numpy()[~tr], want)
        self.assertNotEqual(base, fit.linear_params(fit.linear_fit(rows, t)))   # the base was refitted on the fold's rows

    def test_a_changed_file_is_refused(self):
        with open(self.folder / "s.txt", "a") as f:
            f.write("\n")
        self.assertEqual(store.verify(self.folder), ["s.txt"])
        with self.assertRaises(ValueError):
            store.load_models(self.root)

    def test_other_features_are_refused(self):
        m = store.load_models(self.root)["tabu/CPU"]
        sizes = td.frame(self.rows[["n", "m"]])
        with self.assertRaises(ValueError):
            m.predict(sizes, td.frame(self.feats[["deg_cv", "g"]]))            # same columns, other order
        other = self.feats.copy()
        other.attrs["feature_set"] = "run_graph_metrics"
        with self.assertRaises(ValueError):
            m.predict(sizes, other)                                   # another set's name
        unnamed = pd.DataFrame(self.feats.to_dict("list"))
        m.predict(sizes, unnamed)                                     # no name: the columns decide

    def test_never_overwrites(self):
        with self.assertRaises(FileExistsError):
            store.save(self.folder, "tabu/CPU", self.targets, self.q, {})

    def test_a_released_input_counts_as_the_fits(self):
        man = json.loads((self.folder / "fit.json").read_text())
        man["inputs"]["units"] = [dict(unit="u", tree_sha256="ours")]
        (self.folder / "fit.json").write_text(json.dumps(man))
        original = Path(self.root) / "ORIGINAL.csv"
        archives.write_rows(original, [dict(unit="u", original="ours", released="public")])
        for now, listed, changed in (("ours", False, []), ("public", False, ["u"]), ("public", True, []), ("damaged", True, ["u"])):
            with mock.patch.object(store, "_tree_now", return_value=now), mock.patch.object(paths, "ORIGINAL", original if listed else original.with_name("none")):
                self.assertEqual(store.inputs_current(self.folder), changed)

    def test_a_changed_description_is_reported(self):
        man = json.loads((self.folder / "fit.json").read_text())
        man["inputs"]["description"] = dict(name="timing_fpga", sha256="0" * 64)
        (self.folder / "fit.json").write_text(json.dumps(man))
        self.assertEqual(store.inputs_current(self.folder), ["description timing_fpga"])


class BaseRuns(unittest.TestCase):
    def test_order_groups_decide_and_cover(self):
        tmp = tempfile.TemporaryDirectory()
        data = Path(tmp.name)
        head = SB_HEAD + "\n"
        write(data / "raw/x_small_1/trials.csv", head + "synthetic:a,synthetic,10,20,0.44,sparse,ballistic,1024,100,0,0,0,0.001,1.0,0\n")
        write(data / "raw/x_large_1/trials.csv", head + "synthetic:a,synthetic,10,20,0.44,sparse,ballistic,1024,20,0,0,0,0.001,2.0,0\n"
              "synthetic:a,synthetic,10,20,0.44,sparse,ballistic,1024,100,0,0,0,0.001,3.0,0\n")
        desc = dict(name="t", description="x", sources={}, base_sources={"bSB/CPU": ["raw/x_large_1", "raw/x_small_1"]})
        orig = td.description
        td.description = lambda name: desc   # the description is read from datasets/; replaced for the test
        try:
            self.assertEqual(td.base_rows("t", "bSB/CPU", (("_small_", 100), ("_large_", 20)), data).s_ms.tolist(), [1.0])
            self.assertEqual(td.base_rows("t", "bSB/CPU", (("_large_", 20), ("_small_", 100)), data).s_ms.tolist(), [2.0])
            with self.assertRaises(ValueError):
                td.base_rows("t", "bSB/CPU", (("_small_", 100),), data)
        finally:
            td.description = orig
            tmp.cleanup()


if __name__ == "__main__":
    unittest.main()
