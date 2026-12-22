"""The paper's tables, figure series and printed numbers (evaluation/paper) on constructed data."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from qubo_portfolio.data.profiles import Profile
from qubo_portfolio.evaluation.paper import (comparison_tables, contrasts, decision_times, device_check, drawing, energy_examples, figures,
                                             instance_table, maximum_regret, style)
from qubo_portfolio.evaluation.paper.numbers import Number, listed, span
from qubo_portfolio.evaluation.results.tables import Policy
from qubo_portfolio.execution.simulate import Measured
from qubo_portfolio.scheduling.problem import Batch, Call

LAYOUTS = tuple(style.LAYOUTS)


def observations(batches=20):
    return pd.MultiIndex.from_product([LAYOUTS, style.DEADLINES, range(batches)], names=contrasts.OBSERVATION)


def small_batch():
    """Two jobs, a CPU and a GPU with one configuration each; planned times 10 + N on both, no margins."""
    accepts = np.array([[True, False], [False, True]])
    return Batch(("a", "b"), ("cpu", "gpu"), ("SA/CPU", "bSB/CUDA"), accepts, np.full((2, 2), 10.), np.ones((2, 2)), np.ones((2, 2)),
                 np.ones(2, int), np.ones(2), 100., 80.)


class Style(unittest.TestCase):
    def test_numbers(self):
        self.assertEqual([style.number(v) for v in (.1234, -.1234, -.0001)], ["0.123", "$-0.123$", "-0.000"])
        self.assertEqual(style.difference(-.0001), "0.000")
        self.assertEqual(style.with_interval(.5, -.25, 1), "0.500 [$-0.250$, 1.000]")
        self.assertEqual(style.row(style.bold(["x", "1"])), r"\textbf{x} & \textbf{1} \\")

    def test_span_and_list(self):
        self.assertEqual(span([54.4, 40.9, 47]), "41--54")
        good, bad = (Number("f.tex", "by 41--54 points", "41--54", ours, "h|w", "s") for ours in ("41--54", "41--55"))
        self.assertTrue(good.equal and not bad.equal)
        self.assertIn(r"h\|w", listed([good, bad]))
        self.assertIn("**no**", listed([good, bad]))
        with self.assertRaises(ValueError):
            Number("f.tex", "a quote without it", "41", "41", "", "")


class Comparisons(unittest.TestCase):
    def test_contrast_is_paired_and_weighs_layouts_equally(self):
        i = observations()
        shift = i.get_level_values("layout").map({x: k for k, x in enumerate(LAYOUTS)}).to_numpy(float)
        T = pd.DataFrame({"x": shift, "y": 0.}, index=i)
        families = pd.Series([f"f{b % 5}" for b in i.get_level_values("batch")], index=i)
        c = contrasts.contrast(T, families, "x", "y", 1000)
        self.assertAlmostEqual(c.mean, 2.5)
        self.assertEqual((*np.round(c.family, 9), *np.round(c.batch, 9)), (2.5,) * 4)   # constant within a layout
        self.assertFalse(c.batches_only)

    def test_dagger_needs_only_the_batch_interval_to_exclude_zero(self):
        self.assertTrue(contrasts.Contrast(1, (-1, 2), (.5, 2)).batches_only)
        self.assertFalse(contrasts.Contrast(1, (.5, 2), (.5, 2)).batches_only)
        self.assertFalse(contrasts.Contrast(1, (-1, 2), (-1, 2)).batches_only)

    def test_without_worst_drops_the_worst_of_either(self):
        i = pd.MultiIndex.from_product([["cpu_gpu"], [500, 1000], range(100)], names=contrasts.OBSERVATION)
        b = i.get_level_values("batch").to_numpy(float)
        keep = contrasts.without_worst(pd.DataFrame({"x": b, "y": -b}, index=i), "x", "y")
        self.assertEqual([k[1:] for k, stays in keep.to_dict().items() if not stays], [(500, 0), (500, 99), (1000, 0), (1000, 99)])

    def test_single_best_solver_is_read_from_the_picked_queue(self):
        i = observations(2)
        queues = {f"queue+{a}": float(k) for k, a in enumerate(("SA", "bSB", "dSB", "tabu"))}
        T = pd.DataFrame(queues, index=i)
        picks = comparison_tables.single_best_picks(T.assign(**{"queue+dSB": -1.}))
        self.assertEqual(set(picks.values()), {"dSB"})
        out = comparison_tables.with_bounds(T, picks, pd.Series(0., index=i))
        self.assertTrue((out[style.SINGLE_BEST] == 2).all() and (out[style.ORACLE] == 0).all())
        with self.assertRaises(ValueError):
            comparison_tables.with_bounds(T, picks, pd.Series(0., index=i[1:]))

    def test_closed_gap(self):
        T = pd.DataFrame({style.SINGLE_BEST: 5., style.CHOSEN: 2., style.ORACLE: 1.}, index=observations(2))
        self.assertTrue(np.allclose(comparison_tables.closed_gap(T), .75))

    def test_load_table_marks_the_lowest_of_each_load(self):
        methods = comparison_tables.LOAD_TABLE
        t = pd.DataFrame({(m, w): [float(k if w == "D" else -k)] * 5 for k, m in enumerate(methods) for w in ("D", "2D")}, index=pd.Index(style.DEADLINES))
        line = comparison_tables.load(t).splitlines()[6]
        self.assertEqual(line, r"0.5~s & \textbf{0.000} & 0.000 & 1.000 & $-1.000$ & 2.000 & \textbf{$-2.000$} \\")


class Regret(unittest.TestCase):
    def test_largest_job_regret_keeps_its_sign(self):
        p = Policy("greedy", "forest")
        jobs = pd.DataFrame([(p.id, "cpu_gpu", 500, b, n, v) for b, n, v in ((0, "a", .1), (0, "b", .3), (1, "a", .1), (1, "b", .2))],
                            columns=pd.Index(["policy", *maximum_regret.JOB, "value"]))
        ref = jobs.set_index(maximum_regret.JOB).value.sort_index() * 0 + .25
        R = maximum_regret.batch_regrets(jobs, ref, {"m": p})
        self.assertTrue(np.allclose(R.m, [.05, -.05]))
        with self.assertRaises(ValueError):
            maximum_regret.batch_regrets(jobs, ref.iloc[1:], {"m": p})


class Decisions(unittest.TestCase):
    def test_late_start_shortens_then_loses(self):
        batch = small_batch()   # planning starts at 20
        measured = Measured(np.full((2, 2), 10.), np.ones((2, 2)))
        plan = {"a": (Call(0, "SA/CPU", 70),), "b": (Call(1, "bSB/CUDA", 20),)}
        self.assertEqual(decision_times.delayed(plan, batch, measured, 5.), decision_times.Delayed(0, 0))     # never earlier
        self.assertEqual(decision_times.delayed(plan, batch, measured, 40.), decision_times.Delayed(1, 0))
        self.assertEqual(decision_times.delayed(plan, batch, measured, 95.), decision_times.Delayed(2, 2))

    def test_plan_bars_follow_the_launch_order(self):
        bars = figures.plan_bars({"a": (Call(0, "SA/CPU", 5),), "b": (Call(0, "SA/CPU", 20), Call(1, "bSB/CUDA", 30))}, small_batch())
        self.assertEqual([(b.device, b.job, b.start_ms, b.end_ms) for b in bars], [("cpu", "a", 20, 35), ("cpu", "b", 35, 65), ("gpu", "b", 20, 60)])


class Figures(unittest.TestCase):
    def test_trace_and_profile(self):
        trace = np.stack([np.arange(12.) - N for N in range(4)])          # 11th lowest at N: 10 - N
        profile = Profile(np.array([0, 1, 3]), np.stack([np.arange(11.) - k for k in (0, 5, 9)]))
        a, b = figures.trace_and_profile(trace, profile, (0., 1.), (0., 10.))
        self.assertTrue(np.allclose(a, [90, 80, 70]))
        self.assertTrue(np.allclose(b, [50, np.nan, 10], equal_nan=True))
        self.assertEqual(figures.trace_lines("SA", a, b)[1], "SA,2,80,")

    def test_call_allocation_and_device_time(self):
        rows = [("cpu_gpu", 500, 0, "g", c, ms) for c, ms in (("SA/CPU", 10.), ("SA/CPU@strix", 20.))] + [("cpu_gpu", 500, 0, "q", "SA/CPU", 5.)]
        rows += [("cpu_gpu", 500, 1, "h", c, 1.) for c in ("SA/CPU", "bSB/CUDA", "dSB/CPU")] + [("cpu_gpu", 500, 1, "g", "bSB/CPU", 1.)]
        calls = pd.DataFrame(rows, columns=pd.Index(["layout", "deadline_ms", "batch", "instance", "configuration", "planned_ms"]))
        jobs = figures.calls_per_job(calls, {"g": "mqlib", "h": "mqlib", "q": "generated"})
        n = figures.call_allocation(jobs, [500]).set_index(["pool", "category"]).jobs
        self.assertEqual([n["Max-Cut", c] for c in figures.CATEGORIES], [1, 1, 0, 0, 1])
        self.assertAlmostEqual(figures.several_calls(jobs).at[500, "mqlib"], 200 / 3)
        t = figures.device_time_in_mixed_batches(jobs)                    # batch 1 has no generated job
        self.assertEqual((t.at[500, "mqlib"], t.at[500, "generated"], t.at[500, "batches"]), (30, 5, 1))

    def test_drawings_are_written(self):
        x = pd.DataFrame([(p, t, c, 50.) for p in ("Max-Cut", "generated") for t in (.5, 1.) for c in ("tabu", "SA")],
                         columns=pd.Index(["pool", "deadline_s", "category", "share_percent"]))
        with tempfile.TemporaryDirectory() as d:
            drawing.shares(x).savefig(Path(d) / "x.pdf")
            self.assertGreater((Path(d) / "x.pdf").stat().st_size, 0)
        drawing.plt.close("all")


class Sources(unittest.TestCase):
    def test_first_matching_source(self):
        names = [instance_table.source_of(c).name for c in ("G-set, from Helmberg and Rendl", "biqmac bqp file", "a torus", "a tsp graph", "")]
        self.assertEqual(names, ["G-set", "OR-Library BQP", "other", "TSPLIB", "other"])

    def test_names_must_be_in_one_split_and_pool(self):
        mqlib = pd.DataFrame({"comments": ["biqmac"], "n": [60]}, index=pd.Index(["g"]))
        generated = pd.DataFrame({"family": ["er"], "family_kind": ["graphon"], "n": [70], "weight_magnitude": ["one"], "sign_mode": ["pos"], "field_mode": ["none"]}, index=pd.Index(["q"]))
        text = instance_table.table({"train": ["g", "q"], "validation": [], "test": []}, mqlib, generated)
        self.assertIn(r"\emph{all} &  & 60--70 & 2 & 0 & 0 \\", text)
        self.assertIn(r"Biq Mac library & Max-Cut and QUBO test set of Biq Mac & 60 & 1 & 0 & 0 \\", text)
        for names in ({"train": ["g", "x"], "validation": [], "test": []}, {"train": ["g"], "validation": ["g"], "test": []}):
            with self.assertRaises(ValueError):
                instance_table.table(names, mqlib, generated)

    def test_energy_examples(self):
        draws = np.arange(12.) - 1000
        pools = {"static": {j: ("b", draws) for j in energy_examples.JOBS}, "LS": {j: ("b", draws - 5) for j in energy_examples.JOBS}}
        x = energy_examples.examples(pools, {j: 1000. * k for k, j in enumerate(energy_examples.JOBS, 1)})
        self.assertEqual((x.static_11.iloc[0], x.gain_11.iloc[0], x.gap_gain_best.iloc[1]), (-990, 5, .0025))
        self.assertIn("$1{,}000$ & $-990$ & $-995$ & $+5$ & $+5.0000$ & $+5$", energy_examples.table(x))

    def test_device_check(self):
        rng = np.random.default_rng(0)
        rows = [(f"i{k}", "bsb", N, run, w, w, 1., np.nan) for k in range(30) for N in (1, 2)
                for run, w in (("floor", 1.), ("near", 1. + .01 * rng.standard_normal()), ("far", 2.))]
        points = pd.DataFrame(rows, columns=pd.Index(["instance", "algorithm", "N", "run", "w1", "dq01", "sd_ref", "same_runs"]))
        summary, tests = device_check.compare(points)
        self.assertAlmostEqual(summary.at[("bsb", "far"), "w1_ratio"], 2)
        self.assertLess(tests.at[("bsb", "far", "w1"), "p_holm"], .001)
        self.assertGreater(tests.at[("bsb", "near", "w1"), "p_holm"], .01)


if __name__ == "__main__":
    unittest.main()
