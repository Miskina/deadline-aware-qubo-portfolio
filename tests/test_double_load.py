"""The study with twice as many jobs as devices (design note 22) on constructed tables and batches."""
import itertools
import unittest

import fakes
import numpy as np
import pandas as pd

from qubo_portfolio.evaluation import double_load as dl
from qubo_portfolio.evaluation import main_table
from qubo_portfolio.evaluation.export import MAIN_TABLE
from qubo_portfolio.evaluation.statistics.bootstrap_as_run import sequential_intervals
from qubo_portfolio.execution import simulate
from qubo_portfolio.scheduling.problem import calls
from qubo_portfolio.scheduling.starts import EmptyStart
from qubo_portfolio.scheduling.waterfill import LOAD_TOL, WaterFilling, level_search

PAIRS = {"et_q_plain|minmax_wf": (1.0, 2.0, 3.0), "et_q_plain|cp_Et": (10.0, 20.0, 30.0), "best_single|minmax_wf": (0.5, 100.0, 200.0),
         "knn_euclid|cp_Et": (1000.0, 4.0, 5.0)}
WANT = {dl.STATIC: 40.0, dl.MODOS: 46.0, dl.MEAN: 49.5, dl.WATER_FILLING: 46.0, dl.EMPTY: 100.0, dl.LOCAL_SEARCH: 100.0}


def job_rows(batches=6, layouts=dl.LAYOUTS, seed=1):
    rng, rows = np.random.default_rng(seed), []
    for m, x, B, b in itertools.product(MAIN_TABLE, layouts, (500, 1000), range(batches)):
        rows += [(m, x, B, b, f"i{b}{q}", float(rng.exponential()), int(rng.integers(0, 4))) for q in range(3)]
    return pd.DataFrame(rows, columns=pd.Index(["method", "layout", "deadline_ms", "batch", "instance", "loss", "calls"]))


class DecisionTimes(unittest.TestCase):
    def test_parts_of_every_method_at_the_factor_asked(self):
        rows = [(x, f, w, *(np.array(p) * (1 if f == 2 else 7))) for x in dl.LAYOUTS for f in (1, 2)
                for w, p in (PAIRS | {"timing": (40.0, 0.0, 0.0)}).items()]
        t = pd.DataFrame(rows, columns=pd.Index(["layout", "factor", "what", "predictor_ms", "prep_ms", "solve_ms"]))
        for x in dl.LAYOUTS:
            self.assertEqual({m: dl.decision_ms(t)[m, x] for m in MAIN_TABLE}, WANT)
            self.assertEqual({m: dl.decision_ms(t, 1)[m, x] for m in MAIN_TABLE}, {m: 7 * v for m, v in WANT.items()})

    def test_the_run_s_own_times(self):
        rows = [(x, *w.split("|"), 40.0 if w == "best_single|minmax_wf" else -1.0, *p) for x in dl.LAYOUTS for w, p in PAIRS.items()]
        t = pd.DataFrame(rows, columns=pd.Index(["layout", "model", "policy", "timing_ms", "predictor_ms", "assemble_ms", "solve_ms"]))
        self.assertEqual({m: dl.decision_ms_of_run(t)[m, "cpu_gpu"] for m in MAIN_TABLE}, WANT)


class Planning(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5)
        self.batch = fakes.batch(self.rng, jobs=6, devices=3, configurations=3, Bp=90.0)
        values = {(j, c): fakes.FakeValue(fakes.decreasing(self.rng, 60)) for j in self.batch.jobs for c in self.batch.configurations}
        profiles = {j: fakes.profiles_for(self.rng, self.batch) for j in self.batch.jobs}
        self.prediction = fakes.FakePrediction(values, profiles)

    def test_the_main_table_s_methods(self):
        m = dl.methods("all:c0|c1|c2", dict.fromkeys(self.batch.configurations, 50))
        self.assertEqual(tuple(m), MAIN_TABLE)
        self.assertEqual({k for k, x in m.items() if x.order == "energy_first"}, {dl.MODOS, dl.WATER_FILLING})
        self.assertEqual({k: x.prediction for k, x in m.items() if x.prediction != "forest"}, {dl.STATIC: "", dl.MEAN: "training_mean"})
        self.assertIsInstance(getattr(m[dl.EMPTY].planner, "start"), EmptyStart)
        self.assertIsInstance(getattr(m[dl.LOCAL_SEARCH].planner, "start"), WaterFilling)

    def test_every_method_plays_more_jobs_than_devices(self):
        measured = simulate.Measured(self.batch.F_hat, self.batch.s_hat)
        read = {o: (lambda j, c, N, k=k: np.full(11, k + 1 / (1 + N))) for k, o in enumerate(("gap_first", "energy_first"))}
        for name, m in dl.methods("all:c0|c1|c2", dict.fromkeys(self.batch.configurations, 50)).items():
            o = dl.play(m, self.batch, {"forest": self.prediction, "training_mean": self.prediction}, measured, read)
            self.assertEqual((len(o.values), len(o.calls)), (6, 6))
            self.assertTrue(all(k >= 1 for k in o.calls), name)
            self.assertTrue(all((v > 1) == (m.order == "energy_first") for v in o.values), name)

    def test_the_common_level_is_the_lowest_over_every_map(self):
        level = level_search(self.batch, self.prediction)
        load = np.zeros(3)
        for j, n in enumerate(self.batch.jobs):
            for c in calls(level.plan, n):
                load[c.device] += self.batch.planned_ms(j, c)
        self.assertTrue((load <= self.batch.planning_ms + LOAD_TOL).all())
        prob, z = level.problem, level.problem.levels[level.index - 1]     # one level lower: no map fits (configuration c = device c)
        need = np.full((6, 3), np.inf)
        for j, d in itertools.product(range(6), range(3)):
            n = np.flatnonzero(prob.running_min[j][d] <= prob.reference[j] + z + 1e-12)
            if len(n):
                need[j, d] = self.batch.setup_ms(j, d) + self.batch.iteration_ms(j, d) * int(n[0])
        self.assertGreater(level.index, 0)
        for to in itertools.product(range(3), repeat=6):
            self.assertTrue(any(sum(need[j, d] for j in range(6) if to[j] == d) > self.batch.planning_ms for d in range(3)))


class Tables(unittest.TestCase):
    def test_a_batch_loses_what_its_worst_job_loses(self):
        J = job_rows()
        W = dl.losses(J)
        self.assertEqual(tuple(W.columns), MAIN_TABLE)
        x = J[(J.method == dl.EMPTY) & (J.layout == "cpu_gpu") & (J.deadline_ms == 1000) & (J.batch == 3)]
        self.assertEqual(W.loc[("cpu_gpu", 1000, 3), dl.EMPTY], max(x.loss))

    def test_the_intervals_continue_the_generator_given(self):
        W, rng = dl.losses(job_rows()), np.random.default_rng(3)
        rng.integers(0, 9, 5)
        state = rng.bit_generator.state
        got = dl.differences(W, rng)
        self.assertEqual(list(got.method.unique()), list(MAIN_TABLE[:-1]))
        self.assertEqual(list(got.deadline_ms[:2]), [500, 1000])
        again = np.random.default_rng(0)
        again.bit_generator.state = state
        d = W[dl.STATIC] - W[main_table.CHOSEN]
        first = [d.loc[(x, 500)].to_numpy() for x in dl.LAYOUTS]
        self.assertEqual((got.low[0], got.high[0]), sequential_intervals([first], again, 4000)[0])
        self.assertAlmostEqual(got.difference[0], np.mean([x.mean() for x in first]))
        self.assertNotEqual(got.low[0], dl.differences(W, np.random.default_rng(3)).low[0])

    def test_the_printed_summary_counts_batches_and_calls(self):
        J = job_rows()
        J["calls"] = np.where(J.instance.str.endswith("0"), 0, 2)
        t = dl.text(J, {(m, x): 50.4 for m in MAIN_TABLE for x in dl.LAYOUTS}, "test", np.random.default_rng(0))
        self.assertTrue(t.startswith("test: batches per layout {'cpu_gpu': 6, 'cpu_gpu_strix': 6, 'cpu_gpu_strix_fpga': 6}; charged"))
        self.assertIn("67.0", t)
        self.assertIn("33.33", t)
        self.assertEqual(t.count("; selected lower in "), 5)

    def test_load_table_weights_the_study_s_layouts_equally(self):
        def table(sizes):
            i = pd.MultiIndex.from_tuples([(x, 500, b) for x, (n, _) in sizes.items() for b in range(n)], names=["layout", "deadline_ms", "batch"])
            v = np.concatenate([np.full(n, v) for n, v in sizes.values()])
            return pd.DataFrame({m: v for m in MAIN_TABLE}, index=i)
        a, b, c = dl.LAYOUTS
        T = dl.load_table(table({a: (4, 1.0), b: (2, 2.0), c: (1, 6.0), "cpu_fpga": (3, 99.0)}), table({a: (2, 5.0), b: (1, 6.0), c: (1, 10.0)}))
        self.assertEqual(list(T.columns), [(m, w) for m in dl.LOAD_TABLE for w in ("D", "2D")])
        self.assertEqual(list(T.loc[500]), [3.0, 7.0] * 3)


if __name__ == "__main__":
    unittest.main()
