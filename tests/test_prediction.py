"""Prediction on constructed inputs (no data): forest routing on a hand-built tree, the kNN's and the forest's weights, the
largest-k cap, the barycenter of training profiles at and between their counts, possible profiles, the timing model's base,
design and loading, the margins, and the decision-time lookup."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from qubo_portfolio import gap
from qubo_portfolio.data.profiles import Profile, at
from qubo_portfolio.prediction import performance as pf
from qubo_portfolio.prediction import timing
from qubo_portfolio.prediction.decision_time import DecisionTimes as Decision


def write_forest(folder, trees, train_leaves, counts=None):
    """trees: list of (feature, threshold, left, right) per tree, node ids local to the tree."""
    off = np.cumsum([0] + [len(t[0]) for t in trees])
    np.savez(folder / "forest.npz", feature=np.concatenate([t[0] for t in trees]).astype(np.int32),
             threshold=np.concatenate([t[1] for t in trees]).astype(np.float64),
             left=np.concatenate([t[2] for t in trees]).astype(np.int32), right=np.concatenate([t[3] for t in trees]).astype(np.int32),
             offsets=off.astype(np.int64), train_leaves=np.asarray(train_leaves, np.int32),
             counts=np.ones_like(train_leaves, np.uint16) if counts is None else np.asarray(counts, np.uint16))


class ForestAndNeighbours(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        # tree 0: root splits on feature 0 at 0.5 -> leaf 1 (left) / node 2 splits on feature 1 at -1 -> leaves 3, 4
        t0 = ([0, -2, 1, -2, -2], [0.5, -2, -1.0, -2, -2], [1, -1, 3, -1, -1], [2, -1, 4, -1, -1])
        # tree 1: one split on feature 1 at 0.0 -> leaves 1, 2
        t1 = ([1, -2, -2], [0.0, -2, -2], [1, -1, -1], [2, -1, -1])
        # four training instances: their leaves in each tree
        self.leaves = [[1, 1, 3, 4], [1, 2, 2, 2]]
        write_forest(self.dir, [t0, t1], self.leaves)
        self.forest = pf.Forest.load(self.dir)

    def test_routing(self):
        x = np.array([[0.0, 5.0], [0.5, 5.0], [0.6, -2.0], [0.6, -1.0], [0.6, 0.5]])
        np.testing.assert_array_equal(self.forest.leaves(0, x), [1, 1, 3, 3, 4])
        np.testing.assert_array_equal(self.forest.leaves(1, x), [2, 2, 1, 1, 2])

    def test_routing_in_float32(self):
        # a value above the threshold in float64 but equal to it in float32 goes left, as scikit-learn routes
        thr = np.float64(np.float32(0.5))
        x = np.array([[np.nextafter(thr, 1.0), 0.0]])
        self.assertEqual(np.float32(x[0, 0]), np.float32(thr))
        self.assertEqual(int(self.forest.leaves(0, x)[0]), 1)

    def test_weights(self):
        x = np.array([[0.0, -3.0], [0.6, 0.5]])
        W = self.forest.weights(x)
        # query 0: tree 0 leaf 1 = {0, 1}; tree 1 leaf 1 = {0}
        np.testing.assert_allclose(W[0], [(0.5 + 1.0) / 2, 0.5 / 2, 0, 0])
        # query 1: tree 0 leaf 4 = {3}; tree 1 leaf 2 = {1, 2, 3}
        np.testing.assert_allclose(W[1], [0, 1 / 6, 1 / 6, (1 + 1 / 3) / 2])
        np.testing.assert_allclose(W.sum(1), 1.0)

    def test_counts_weight_the_shares(self):
        write_forest(self.dir, [([0, -2, -2], [0.0, -2, -2], [1, -1, -1], [2, -1, -1])], [[1, 1, 2]], counts=[[3, 1, 1]])
        np.testing.assert_allclose(pf.Forest.load(self.dir).weights(np.array([[-1.0]])), [[0.75, 0.25, 0.0]])

    def test_knn(self):
        z = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [-1.0, 0.0], [5.0, 5.0]])
        np.savez(self.dir / "knn.npz", train_features=z, k=np.int64(2))
        W = pf.NearestNeighbours.load(self.dir).weights(np.array([[0.1, 0.0], [0.0, 0.0]]))
        np.testing.assert_array_equal(W[0], [0.5, 0.5, 0, 0, 0])
        np.testing.assert_array_equal(W[1], [0.5, 0.5, 0, 0, 0])   # 1 and 3 tie at distance 1: the earlier wins

    def test_top(self):
        W = np.array([[0.1, 0.4, 0.2, 0.3], [0.25, 0.25, 0.25, 0.25]])
        T = pf.top_k(W, 2)
        np.testing.assert_allclose(T[0], [0, 4 / 7, 0, 3 / 7])
        self.assertEqual(int((T[1] > 0).sum()), 2)
        np.testing.assert_allclose(T.sum(1), 1.0)

    def test_training_mean(self):
        np.testing.assert_array_equal(pf.TrainingMean(4).weights(np.zeros((2, 3))), np.full((2, 4), 0.25))


def training_set(rng, n_train=5, sets=("a", "b")):
    """Training profiles: per set and instance a grid from 0 and 12 sorted runs per row, decreasing in N; bounds per instance."""
    energy = {s: [] for s in sets}
    bounds = []
    for j in range(n_train):
        L = -100.0 - j
        bounds.append((L, 50.0))
        for s in sets:
            grid = np.unique(np.r_[0, 1, rng.integers(2, 400, rng.integers(1, 6))])
            base = rng.uniform(0, 40) * np.exp(-np.arange(len(grid)) * rng.uniform(0.1, 1.0))
            rows = L + np.sort(base[:, None] + rng.uniform(0, 3, (len(grid), 12)), axis=1)
            rows[-1, :3] = L - 1e-9 * abs(L) if j == 0 else rows[-1, :3]   # instance 0 reaches the gap floor
            rows = np.sort(np.minimum.accumulate(rows, axis=0), axis=1)
            energy[s].append(Profile(grid, rows[:, :pf.RANK]))
    return pf.TrainingProfiles([f"t{j}" for j in range(n_train)], energy, bounds)


def weighted_value(tp, s, w, N):
    """The barycenter read directly: sum_j w_j (11th-lowest gap of profile j at N, energy first)."""
    return sum(w[j] * gap.gap(at(Profile(tp.energy[s][j].grid, tp.energy[s][j].runs[:, 10:11]), N)[..., 0], *tp.bounds[j])
               for j in range(len(w)) if w[j] > 0)


class Barycenter(unittest.TestCase):
    def setUp(self):
        self.tp = training_set(np.random.default_rng(1))
        self.w = np.array([0.1, 0.0, 0.5, 0.25, 0.15])

    def test_value_at_the_counts(self):
        tp = self.tp
        for j in range(5):
            p = tp.energy["a"][j]
            v = tp.value("a", j, p.grid)
            np.testing.assert_array_equal(v, gap.gap(p.runs[:, 10], *tp.bounds[j]))

    def test_gap_floor_knots(self):
        tp = self.tp
        k = tp.knots("a", 0)
        g = tp.energy["a"][0].grid
        self.assertTrue(set(g).issubset(set(k)))
        d = tp.value("a", 0, np.arange(g[-1] + 1))
        steps = np.flatnonzero((d[1:] == 0) != (d[:-1] == 0))
        self.assertTrue(set(steps).issubset(set(k)) and set(steps + 1).issubset(set(k)))

    def test_average_at_and_between_counts(self):
        tp, w = self.tp, self.w
        j = np.flatnonzero(w)
        U, V = tp.slopes("a").average(w[j], j)
        self.assertEqual(set(U), set(np.unique(np.concatenate([tp.knots("a", x) for x in j]))))
        np.testing.assert_allclose(V, weighted_value(tp, "a", w, U), rtol=0, atol=1e-12)
        c = pf.WeightedMeanValue(U, V)
        N = np.arange(c.end + 1)
        np.testing.assert_allclose(c.values(c.end), weighted_value(tp, "a", w, N), rtol=0, atol=2e-10)
        np.testing.assert_array_equal(c.values(c.end)[1:], c.at(N[1:]))
        self.assertEqual(c.end, max(tp.end("a", x) for x in j))
        np.testing.assert_array_equal(c.values(c.end + 50), c.values(c.end))

    def test_best(self):
        tp, w = self.tp, self.w
        j = np.flatnonzero(w)
        c = pf.WeightedMeanValue(*tp.slopes("b").average(w[j], j))
        h = c.values(c.end)
        for n in (0, 1, 2, 7, c.end // 2, c.end, c.end + 10):
            v, N = c.best(n)
            m = h[:min(n, c.end) + 1]
            self.assertEqual(v, m.min())
            self.assertEqual(N, int(np.flatnonzero(m == m.min())[-1]) if n <= c.end else (n if c.at([n])[0] <= m.min() else N))

    def test_best_ties(self):
        c = pf.WeightedMeanValue([0, 1, 4, 16], [0.5, 0.3, 0.3, 0.4])
        self.assertEqual(c.best(16), (0.3, 4))     # ties go to the largest N
        self.assertEqual(c.best(3), (0.3, 3))      # between knots: n itself, the interpolated value equal
        flat = pf.WeightedMeanValue([0, 1, 8], [0.5, 0.2, 0.2])
        self.assertEqual(flat.best(20), (0.2, 20))  # flat beyond the end: the largest n

    def test_possible_profiles(self):
        tp = self.tp
        names = ["q0", "q1"]
        W = np.array([[0.2, 0.0, 0.3, 0.5, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]])
        pred = pf.ProfilePrediction(tp, names, W, W, {"conf_a": "a", "conf_b": "b"})
        pp = pred.possible_profiles("q0")
        np.testing.assert_array_equal(pp.rows, [0, 2, 3])
        np.testing.assert_allclose(pp.weights, [0.2, 0.3, 0.5])
        self.assertEqual(pp.end("conf_b"), max(tp.end("b", x) for x in (0, 2, 3)))
        Ns = np.array([0, 1, 5, 17, 1000])
        T = pp.lowest("conf_a", Ns)
        self.assertEqual(T.shape, (3, 5, pf.RANK))
        for i, x in enumerate((0, 2, 3)):
            p = tp.energy["a"][x]
            np.testing.assert_array_equal(T[i], at(p.map(lambda E, b=tp.bounds[x]: gap.gap(E, *b)), Ns))
        for n in (0, 1, 30, 1000):
            brute = np.array([tp.value("a", x, np.arange(n + 1)).min() for x in (0, 2, 3)])
            np.testing.assert_allclose(pp.best_single("conf_a", n), brute, rtol=0, atol=1e-13)
        c = pred.value("q1", "conf_a")
        np.testing.assert_allclose(c.values(c.end), tp.value("a", 1, np.arange(c.end + 1)), rtol=0, atol=2e-10)


def sizes_and_features(rng, n=6):
    sizes = pd.DataFrame({"n": rng.integers(20, 3000, n), "m": rng.integers(30, 2000, n)})
    sizes.loc[0, ["n", "m"]] = [3000, int(0.97 * 3000 * 2999 / 2)]   # dense
    f = pd.DataFrame({"density": rng.uniform(size=n), "g": rng.normal(size=n), "h": [np.nan] + list(rng.normal(size=n - 1))})
    return sizes, f


class TimingModel(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)
        self.dir = Path(tempfile.mkdtemp())

    def write(self, kind="linear"):
        import lightgbm
        folder = self.dir / "tabu" / "m1_cpu"
        folder.mkdir(parents=True)
        X = self.rng.normal(size=(200, 4))
        cols = {"F": ["log_n", "log_runs", "density", "g"], "s": ["log_nnz", "full", "h", "density_eng"]}
        targets = {}
        for t in ("F", "s"):
            b = lightgbm.train(dict(objective="huber", verbose=-1, num_threads=1, seed=0), lightgbm.Dataset(X, self.rng.normal(size=200),
                               feature_name=cols[t]), 5)
            (folder / f"{t}.txt").write_text(b.model_to_string())
            targets[t] = dict(columns=cols[t], base=dict(kind="linear", coefficients=[1.0, 0.01, 0.001, 2.0, 0.02, 1e-5]))
        (folder / "base.json").write_text(json.dumps(dict(configuration="tabu/CPU", targets=targets)))
        (folder / "margins.json").write_text(json.dumps(dict(log_error=dict(F=0.05, s=-0.02))))
        return lightgbm

    def test_linear_base_and_encoding(self):
        m = timing.LinearBase(dict(coefficients=[1.0, 0.5, 0.25, 2.0, 0.125, 0.0625]))
        n, mm = np.array([10, 10]), np.array([5, 40])
        rows = pd.DataFrame({"n": n, "nnz": 2 * mm, "layout": m.layout(n, mm, 2 * mm / (n * (n - 1)))})
        self.assertEqual(list(rows.layout), ["csr", "full"])
        np.testing.assert_allclose(np.exp(m.log_ms("s", rows)), [1 + 5 + 2.5, 2 + 1.25 + 6.25])

    def test_layout_rule_sa(self):
        p = dict(split=dict(dense_min_n=100, dense_min_density=0.9), threads=8, ref_runs=1024.0,
                 csr_kernel=dict(cache_bytes=1e6, width=0.5, bytes_per_nnz=8.0, ref_runs=1024.0),
                 csr_init=dict(r0=1.0, width=1.0, alpha=0.5), full_init=dict(r0=1.0, width=1.0, alpha=0.5),
                 vectors=dict(csr_kernel=[1.0, 0, 0, 0], full_kernel=[2.0, 0, 0, 0], csr_overhead=[0.5, 0, 0], full_overhead=[0.7, 0, 0],
                              csr_init=[0.0, 0, 0], full_init=[0.0, 0, 0]))
        b = timing.LayoutBase(p)
        n, m = np.array([99, 100, 100]), np.array([4851, 4950, 4000])
        self.assertEqual(list(b.layout(n, m, 2 * m / (n * (n - 1)))), ["csr", "full", "csr"])
        rows = pd.DataFrame({"n": n, "m": m, "num_samples": 1024})
        np.testing.assert_allclose(np.exp(b.log_ms("s", rows)), [1.0, 2.0, 1.0])
        np.testing.assert_allclose(np.exp(b.log_ms("F", rows)), [0.5, 0.7, 0.5])

    def test_load_and_predict(self):
        lightgbm = self.write()
        models = timing.load_models(self.dir)
        m = models["tabu/CPU"]
        self.assertEqual((m.algorithm, m.device), ("tabu", "m1_cpu"))
        sizes, f = sizes_and_features(self.rng)
        rows = m.rows(sizes.n.to_numpy(), sizes.m.to_numpy())
        self.assertEqual(rows.layout[0], "full")
        F, s = m.predict(sizes, f)
        X = timing.design(rows, f, m.F.columns, log_runs=True)
        np.testing.assert_array_equal(X[:, 1], np.log(1024.0))
        np.testing.assert_array_equal(X[:, 2], f.density.to_numpy())   # the feature named density, not the size term
        np.testing.assert_array_equal(F, np.exp(m.F.base.log_ms("F", rows) + lightgbm.Booster(model_file=str(self.dir / "tabu/m1_cpu/F.txt")).predict(X)))
        Xs = timing.design(rows, f, m.s.columns, log_runs=False)
        self.assertEqual(Xs[0, 2], 0.0)   # a missing feature counts as 0
        np.testing.assert_array_equal(Xs[:, 3], rows.density.to_numpy())
        np.testing.assert_array_equal(s, np.exp(m.s.base.log_ms("s", rows) + m.s.booster.predict(Xs)))
        F2, s2 = timing.predict(models, ["tabu/CPU"], sizes, f)
        np.testing.assert_array_equal(F2[:, 0], F)
        with self.assertRaises(KeyError):
            timing.design(rows, f.drop(columns="g"), m.F.columns, log_runs=True)

    def test_margins(self):
        self.write()
        margins = timing.load_margins(self.dir)
        self.assertEqual(margins["tabu/CPU"], timing.Margins(1 + np.expm1(0.05), 1.0))   # a negative log error gives no margin
        M = timing.margin_table(margins, ["tabu/CPU"])
        np.testing.assert_array_equal(M, [[1 + np.expm1(0.05), 1.0]])
        np.testing.assert_array_equal(timing.margins_of([0.05, -0.02]), M[0])


class DecisionTimes(unittest.TestCase):
    def test_lookup(self):
        d = Path(tempfile.mkdtemp())
        pd.DataFrame(dict(layout=["cpu_gpu", "cpu_gpu"], k=[2, 2], model=["forest", "knn"], policy=["copies", "copies"],
                          total_ms=[40.25, 12.5])).to_csv(d / "overhead_plan.csv", index=False)
        pd.DataFrame(dict(split=["valid", "valid"], k=[2, 2], batch=[0, 1], features_max_ms=[1.5, 30.0], features_sum_ms=[2.0, 31.0])
                     ).to_csv(d / "batch_features.csv", index=False)
        dt = Decision(d)
        self.assertEqual(dt.decision_ms("cpu_gpu", "forest", "copies", "valid", 2, 1), 70.25)
        self.assertEqual(dt.planning_ms(500, "cpu_gpu", "knn", "copies", "valid", 2, 0), 500.0 - 12.5 - 1.5)
        with self.assertRaises(KeyError):
            dt.planning_ms(500, "cpu_gpu", "knn", "copies", "valid", 3, 0)


if __name__ == "__main__":
    unittest.main()
