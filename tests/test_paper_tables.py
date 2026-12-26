"""The paper's tables, figure series and printed numbers (evaluation/paper) on constructed data."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from qubo_portfolio.data.profiles import Profile
from qubo_portfolio.evaluation.export import METHODS
from qubo_portfolio.evaluation.paper import (change_figures, comparison_tables, contrasts, decision_times, device_check, drawing, energy_examples, figures,
                                             instance_table, maximum_regret, reachable, readable, study_tables, style, tie_order)
from qubo_portfolio.evaluation.paper.numbers import Number, listed, rows, span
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
        text = listed([good, bad])
        self.assertEqual(text.splitlines()[0], "1 of the 2 numbers in the paper's text are the same here")
        self.assertIn("41--55   DIFFERS: the paper has 41--54", text)
        self.assertEqual(rows([good, bad]).same.to_list(), [True, False])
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
            for name in ("one.pdf", "two.pdf"):
                drawing.save(drawing.shares(x, drawing.WINNERS), Path(d) / name, drawing.PLAIN)
            self.assertTrue((Path(d) / "one.pdf").read_bytes().startswith(b"%PDF-"))
            self.assertEqual((Path(d) / "one.pdf").read_bytes(), (Path(d) / "two.pdf").read_bytes())
        with self.assertRaises(ValueError):
            drawing.shares(x, drawing.CALLS)

    def test_changes_between_policies(self):
        i = observations()
        T = pd.DataFrame({m: v for m, v in zip(change_figures.METHODS, (5., 4., 3., 1., 4.5))}, index=i)   # static, greedy, water-filling, chosen, empty start
        families = pd.Series([f"f{b % 5}" for b in i.get_level_values("batch")], index=i)
        x = change_figures.policy_effects(T, families)
        self.assertEqual(x.groupby("panel").reduction_mean_pp.unique().map(lambda v: [round(float(k), 9) for k in v]).to_dict(), {"a": [4], "b": [1], "c": [2]})
        y = change_figures.paired_changes(T).set_index(["deadline_s", "start", "direction"]).sort_index(kind="stable")
        better = y.loc[(.5, "water-filling start (chosen)", "improvement")]
        self.assertEqual(better.change_threshold_pp.to_list(), [.001, 2])
        self.assertTrue(np.allclose(better.share_of_batches_percent, [100, 0]))
        worse = y.loc[(.5, "empty start", "deterioration")]
        self.assertEqual(worse.change_threshold_pp.to_list(), [.001, 1.5])

    def test_winners_of_a_single_call(self):
        gaps = {"a": {"SA": 0., "tabu": .5, "bSB": .5, "dSB": .5}, "b": dict.fromkeys(("SA", "tabu", "bSB", "dSB"), .1), "c": {"SA": .1, "tabu": .1, "bSB": .5, "dSB": .5}}
        found = reachable.Reachable({}, {n: {a: np.full(5, v) for a, v in g.items()} for n, g in gaps.items()})
        x = reachable.winners(found, {"a": "mqlib", "b": "mqlib", "c": "generated"}, dict.fromkeys(gaps, (0., 1.)))
        n = x.loc[x.deadline_s == .5].set_index(["pool", "category"]).instances
        self.assertEqual(n[n > 0].to_dict(), {("Max-Cut", "SA"): 1, ("Max-Cut", "all four tied"): 1, ("generated", "2-3 tied"): 1})


class StudyTables(unittest.TestCase):
    def test_live(self):
        i = pd.MultiIndex.from_product([["cpu_gpu", "cpu_gpu_strix"], style.DEADLINES, range(2)], names=contrasts.OBSERVATION)
        runs = pd.DataFrame({"loss_live": .25, "loss_sim": .125, "late_ms": [0., 5.] * 10}, index=i)
        self.assertIn(r"0.5~s & 0.250 & 0.125 & 50.0 & 1.00 & 0.250 & 0.125 & 50.0 & 1.00 \\", study_tables.live_table({"validation": runs, "test": runs}))

    def test_cells_rounded_twice_are_named(self):
        rows_ = [(g, m, B, -.0188 if g == "batch" else .001, 1.) for g in study_tables.GROUPS for m, B in study_tables.COMPARED]
        x = pd.DataFrame(rows_, columns=pd.Index(["grouping", "method", "deadline_ms", "low", "high"]))
        self.assertEqual(study_tables.rounded_twice(x), [])
        self.assertIn("Batch & $-18.84$", study_tables.bootstrap_groups(x.assign(low=-.018834728)))
        notes = study_tables.rounded_twice(x.assign(low=x.low.where(x.low > 0, -.018834728)))
        self.assertEqual(len(notes), len(study_tables.COMPARED))
        self.assertIn("the value is -18.834728", notes[0])

    def test_as_text(self):
        latex = style.tabular("lrr", [r" & \multicolumn{2}{c}{both loads} \\", r"\cmidrule(lr){2-3}", r"Policy & 0.5~s & 1~s \\"], [r"\textbf{x} & $-1{,}000$ & 5\% \\", style.RULE, style.section("rest", 3)])
        self.assertEqual(readable.as_text(latex).splitlines(), ["         both loads", "Policy   0.5 s  1 s", "-------------------", "x *     -1,000   5%", "-------------------", "rest"])

    def test_tie_order_is_read_for_water_filling_only(self):
        ids = [METHODS[m].id for m in (style.WATER_FILLING, style.CHOSEN)]
        jobs = pd.DataFrame([(p, "cpu_gpu", 500, 0, n, k) for p in ids for k, n in enumerate("ab")], columns=pd.Index([*tie_order.JOB, "position"]))
        with tempfile.TemporaryDirectory() as d:
            jobs.assign(source_order=1 - jobs.position).to_csv(Path(d) / "jobs.csv.gz", index=False)
            self.assertEqual(tie_order.paper_order(jobs, Path(d)).source_order.to_list(), [1, 0, 0, 1])
            with self.assertRaises(ValueError):
                tie_order.paper_order(jobs.assign(batch=1), Path(d))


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
