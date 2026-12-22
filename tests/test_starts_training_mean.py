"""The local search's other starts and the training mean's predictions on constructed inputs (design note 15)."""
import sys
import tempfile
import unittest
from pathlib import Path
from typing import cast

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fakes  # noqa: E402
from test_scheduling import enumerate_expected_max  # noqa: E402

from qubo_portfolio.data.profiles import Profile, at  # noqa: E402
from qubo_portfolio.prediction.performance import TrainingProfiles  # noqa: E402
from qubo_portfolio.prediction.performance import training_mean as tm  # noqa: E402
from qubo_portfolio.scheduling import local_search as ls  # noqa: E402
from qubo_portfolio.scheduling.problem import RANK, calls  # noqa: E402
from qubo_portfolio.scheduling.starts import STARTS, EmptyStart, FirstPass, empty_start  # noqa: E402


def setup_batch(rng, K, D, Bp=None):
    b = fakes.batch(rng, jobs=K, devices=D, configurations=int(rng.integers(D, 4)), Bp=float(rng.uniform(40, 120) if Bp is None else Bp))
    profiles = {job: fakes.profiles_for(rng, b) for job in b.jobs}
    curves = {(job, c): fakes.FakeValue(profiles[job].weights @ profiles[job].draws[c][:, :, RANK - 1]) for job in b.jobs for c in b.configurations}
    return b, fakes.FakePrediction(curves, profiles)


def plan_value(b, pred, plan):
    """V-hat of a plan by enumeration of the possible profiles."""
    regrets, weights = [], []
    for j, job in enumerate(b.jobs):
        x = ls.job_state(b, j, pred.possible_profiles(job))
        P = pred.possible_profiles(job)
        cs = calls(plan, job)
        if cs:
            v = np.array([np.sort(np.concatenate([P.lowest(c.configuration, [c.N])[l, 0] for c in cs]))[RANK - 1] for l in range(len(P.weights))])
        else:
            v = np.full(len(P.weights), b.zero_values[j])
        regrets.append(v - x.reference)
        weights.append(P.weights)
    return enumerate_expected_max(regrets, weights)


class Starts(unittest.TestCase):
    def test_empty_start_has_no_calls(self):
        b, pred = setup_batch(np.random.default_rng(0), 3, 2)
        p = EmptyStart().plan(b, pred).plan
        self.assertEqual(set(p), set(b.jobs))
        self.assertTrue(all(calls(p, job) == () for job in b.jobs))

    def test_first_pass_is_repair_of_the_empty_plan(self):
        """One call per job that has a candidate fitting its device's free time, each job hardest first given the least expected
        regret that fits (ties to the shorter), written out here; no move; V-hat by enumeration."""
        rng = np.random.default_rng(1)
        for _ in range(60):
            b, pred = setup_batch(rng, int(rng.integers(1, 4)), int(rng.integers(1, 3)))
            info = FirstPass().plan(b, pred)
            self.assertEqual((info.counts["moves"], info.counts["transfers"]), (0, 0))
            states = [ls.job_state(b, j, pred.possible_profiles(job)) for j, job in enumerate(b.jobs)]
            single = [(x.draws[:, :, -1] - x.reference[:, None]).T @ x.weights for x in states]
            load = np.zeros(len(b.devices))
            want = {}
            for q in sorted(range(len(states)), key=lambda q: -single[q].min()):
                x = states[q]
                fit = [a for a in range(len(x.t)) if x.t[a] <= b.planning_ms - load[x.device[a]] + 1e-9]
                if fit:
                    a = min(fit, key=lambda a: (single[q][a], x.t[a]))
                    want[b.jobs[q]] = (x.calls[a],)
                    load[x.device[a]] += x.t[a]
                else:
                    want[b.jobs[q]] = ()
            self.assertEqual({job: calls(info.plan, job) for job in b.jobs}, want)
            self.assertAlmostEqual(info.value, plan_value(b, pred, info.plan), delta=1e-12)

    def test_search_from_the_empty_start(self):
        """FirstPass with the step limit lifted is the local search from the empty start; the search never ends above its
        first pass, and fills the devices within B'."""
        rng = np.random.default_rng(2)
        moved = 0
        for _ in range(60):
            b, pred = setup_batch(rng, int(rng.integers(1, 4)), int(rng.integers(1, 3)))
            first = FirstPass().plan(b, pred)
            for transfer in (False, True):
                full = empty_start(transfer).plan(b, pred)
                lifted = FirstPass(transfer=transfer, max_moves=ls.MAX_MOVES).plan(b, pred)
                self.assertEqual((lifted.plan, lifted.value, lifted.counts), (full.plan, full.value, full.counts))
                self.assertLessEqual(full.value, first.value + 1e-12)
                self.assertAlmostEqual(full.value, plan_value(b, pred, full.plan), delta=1e-12)
                load = np.zeros(len(b.devices))
                for j, job in enumerate(b.jobs):
                    for c in calls(full.plan, job):
                        load[c.device] += b.planned_ms(j, c)
                self.assertTrue((load <= b.planning_ms + 1e-6).all())
                moved += cast(int, full.counts["moves"]) + cast(int, full.counts["transfers"])
        self.assertGreater(moved, 20)

    def test_names(self):
        self.assertEqual(set(STARTS), {"empty", "first_pass"})
        empty, first = STARTS["empty"](), STARTS["first_pass"]()
        assert isinstance(empty, ls.LocalSearch) and isinstance(first, FirstPass)
        self.assertIsInstance(empty.start, EmptyStart)
        self.assertTrue(empty.transfer)
        self.assertEqual(first.max_moves, 0)


def training(rng, n=3, sets=("a", "b"), floor=False):
    """A constructed TrainingProfiles: n instances, each with its own grid, energies sorted, bounds (-10, 20)."""
    energy = {}
    for s in sets:
        ps = []
        for i in range(n):
            grid = np.r_[0, np.unique(np.r_[1, rng.integers(2, 400, size=int(rng.integers(2, 6)))])]
            e = np.sort(rng.uniform(-5, 5, (len(grid), RANK + 3)), axis=1) - np.arange(len(grid))[:, None] * 0.3
            if floor and i == 0:
                e[-2:] = -10.0       # the gap floor 0 from the second-to-last count on
            ps.append(Profile(grid.astype(np.int64), np.sort(e, axis=1)[:, :RANK]))
        energy[s] = ps
    return TrainingProfiles([f"t{i}" for i in range(n)], energy, [(-10.0, 20.0)] * n)


class TrainingMean(unittest.TestCase):
    def test_uniform_values(self):
        """At the union of the knots: the plain mean of the training curves (energy first); between knots linear in log N;
        rounded to 10 decimals; flat beyond the last knot."""
        rng = np.random.default_rng(3)
        T = training(rng, floor=True)
        for s in ("a", "b"):
            v = tm.uniform_values(T, s)
            U = tm.union_knots(T, s)
            self.assertEqual(v.end, U[-1])
            self.assertTrue(np.array_equal(v.D, np.round(v.D, 10)))
            mean = np.mean([T.value(s, j, U) for j in range(3)], axis=0)
            np.testing.assert_allclose(v.D[U], np.round(mean, 10), rtol=0, atol=2e-10)
            N = np.arange(1, U[-1] + 1)
            between = np.interp(np.log(N), np.log(U[1:].astype(float)), mean[1:])
            np.testing.assert_allclose(v.D[1:], between, rtol=0, atol=1e-9)
            self.assertTrue(np.array_equal(v.values(U[-1] + 50), v.D))
            self.assertTrue(np.array_equal(v.values(3), v.D[:4]))

    def test_rounded_once(self):
        """Interpolated from the unrounded knot values, then rounded: not the knot values rounded first (WeightedMeanValue)."""
        T = training(np.random.default_rng(4))
        U = tm.union_knots(T, "a")
        V = tm.knot_values(T, "a", U)
        once = np.round(at(Profile(U, V[:, None]), np.arange(U[-1] + 1))[:, 0], 10)
        self.assertTrue(np.array_equal(tm.uniform_values(T, "a").D, once))

    def test_best_reads_knots_and_n(self):
        D = np.round(np.array([0.9, 0.5, 0.4, 0.3, 0.3, 0.35, 0.3, 0.2, 0.25, 0.25]), 10)
        v = tm.UniformValue(D, np.array([0, 1, 4, 6, 9]))
        self.assertEqual(v.best(0), (0.9, 0))
        self.assertEqual(v.best(3), (0.3, 3))        # n itself, not a knot
        self.assertEqual(v.best(5), (0.3, 4))        # the knot 4, not 5 (0.35); the lower 0.3 at 3 is not read
        self.assertEqual(v.best(6), (0.3, 6))        # ties to the larger N
        self.assertEqual(v.best(8), (0.25, 8))       # the lower 0.2 at 7 is neither a knot nor n: not read
        self.assertEqual(v.best(9), (0.25, 9))
        self.assertEqual(v.best(50), (0.25, 50))     # beyond the end: flat, ties to the larger N

    def test_mean_grid(self):
        for end in (1, 2, 7, 100, 104855):
            N = tm.mean_grid(end)
            self.assertEqual((N[0], N[-1]), (1, end))
            self.assertTrue(np.all(np.diff(N) > 0))
            if end > 200:
                self.assertTrue(np.all(N[1:] / N[:-1] < 1.03 + 1.0 / N[:-1]))

    def test_mean_tails(self):
        rng = np.random.default_rng(5)
        T = training(rng, n=4)
        p = tm.mean_tails(T, "a", chunk=3)
        end = max(T.end("a", j) for j in range(4))
        self.assertEqual(p.end, end)
        np.testing.assert_array_equal(p.grid[1:], tm.mean_grid(end))
        want = sum(T.lowest("a", j, p.grid[1:]) for j in range(4)) / 4
        np.testing.assert_allclose(p.runs[1:], want, rtol=0, atol=1e-15)
        np.testing.assert_allclose(p.runs[0], sum(T.gaps["a"][j].runs[0] for j in range(4)) / 4, rtol=0, atol=1e-15)
        self.assertTrue(np.array_equal(tm.mean_tails(T, "a").runs, tm.mean_tails(T, "a", chunk=64).runs))

    def test_mean_profile(self):
        rng = np.random.default_rng(6)
        T = training(rng, floor=True)
        conf = {"A/CPU": "a", "A/GPU": "a", "B/CPU": "b"}
        P = tm.MeanProfile({s: tm.mean_tails(T, s) for s in ("a", "b")}, conf)
        np.testing.assert_array_equal(P.weights, [1.0])
        for c, s in conf.items():
            tails = P.tails[s]
            self.assertEqual(P.end(c), tails.end)
            low = P.lowest(c, tails.grid)
            self.assertEqual(low.shape, (1, len(tails.grid), RANK))
            np.testing.assert_array_equal(low[0], tails.runs)
            for n in (0, 1, 5, tails.end // 2, tails.end, tails.end + 9):
                every = at(tails, np.arange(n + 1))[:, RANK - 1].min()
                self.assertAlmostEqual(float(P.best_single(c, n)[0]), float(every), delta=1e-12)

    def test_curve_knots_find_the_floor(self):
        c = Profile(np.array([0, 1, 10, 100]), np.array([[0.5], [0.4], [0.1], [0.0]]))
        k = tm.curve_knots(c)
        self.assertTrue(set(k) >= {0, 1, 10, 100})
        d = at(c, np.arange(10, 101))[:, 0]
        first_zero = 10 + int(np.flatnonzero(d == 0)[0])
        self.assertIn(first_zero, k)
        self.assertIn(first_zero - 1, k)

    def test_prediction(self):
        rng = np.random.default_rng(7)
        T = training(rng)
        pred = tm.training_mean(T, {"A/CPU": "a", "B/CPU": "b"})
        self.assertIs(pred.value("x", "A/CPU"), pred.value("y", "A/CPU"))
        self.assertIs(pred.possible_profiles("x"), pred.possible_profiles("y"))
        self.assertTrue(np.array_equal(pred.value("x", "B/CPU").D, tm.uniform_values(T, "b").D))

    def test_local_search_charge(self):
        rows = ["layout,k,model,policy,timing_ms,predictor_ms,assemble_ms,solve_ms,total_ms",
                "L1,2,best_single,minmax_wf,0.1,0.2,9,9,9", "L1,2,knn_euclid,cp_Et,9,9,0.3,0.4,9",
                "L1,2,knn_euclid,minmax_wf,9,9,9,9,9", "L1,2,best_single,cp_Et,9,9,9,9,9"]
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "overhead_plan.csv").write_text("\n".join(rows) + "\n")
            self.assertEqual(tm.local_search_charge(d), {"L1": 0.1 + 0.2 + 0.3 + 0.4})

    def test_local_search_on_the_training_mean(self):
        """The training mean drives water-filling and the local search: one possible profile, so V-hat is that profile's
        largest regret."""
        rng = np.random.default_rng(8)
        T = training(rng, n=4)
        b = fakes.batch(rng, jobs=2, devices=2, configurations=2, Bp=120.0)
        conf = {c: s for c, s in zip(b.configurations, ("a", "b"))}
        pred = tm.training_mean(T, conf)
        info = ls.LocalSearch().plan(b, pred)
        self.assertAlmostEqual(info.value, plan_value(b, pred, info.plan), delta=1e-12)
        self.assertAlmostEqual(info.value, max(info.job_values.values()), delta=1e-12)


if __name__ == "__main__":
    unittest.main()
