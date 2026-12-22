"""The profile builder and the paper's grid rule on constructed inputs (no data, no solver): a sampler whose value at a count is a
formula. Refinement where and only where the miss exceeds the tolerance; the start points; the jump to a top count; the doublings
with the 5 s cut and its bisection; tabu's selection from a long run; the order of measurement."""
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from qubo_portfolio.measure import paper_rule as R
from qubo_portfolio.measure.profile_builder import GridRule, build_profile, end_drop, refine
from qubo_portfolio.measure.samplers import RUNS, TabuRunsSampler

VALUE = lambda E: float(E[0])  # noqa: E731  (the constructed samplers put the value in every run)


class Formula:
    """A sampler whose runs at N all equal f(N); it records every call."""
    name = "formula"

    def __init__(self, f):
        self.f, self.calls = f, []

    def prepare(self, instance, seed):
        self.seed = seed

    def sample(self, N, runs):
        self.calls.append(int(N))
        return np.full(runs, float(self.f(int(N))))

    def settings(self):
        return {}


INST = R.Instance("mqlib", "constructed", 200, 0.05)          # L - 1 = ceil(200 (1 + ln 11)) = 680
L1 = R.trace_steps(INST.n, INST.density)


class Refinement(unittest.TestCase):
    def test_linear_in_log_needs_one_midpoint_per_interval(self):
        N = R.log_grid(1000)
        start = np.flatnonzero(np.isin(N, R.every_kth_exponent(1000)))
        f = lambda n: 5 - 0.7 * math.log(n)  # noqa: E731
        order = refine(N, start, lambda i: f(N[i]), 0.1)
        self.assertEqual(order[:len(start)], list(start))
        rest = order[len(start):]
        gaps = [(a, b) for a, b in zip(start[:-1], start[1:]) if b - a > 1]
        self.assertEqual(len(rest), len(gaps))   # one midpoint per interval with room, never split further
        for (a, b), m in zip(reversed(gaps), rest):   # the stack pops the last interval first
            x = np.log(N.astype(float))
            inside = np.arange(a + 1, b)
            self.assertEqual(m, int(inside[np.argmin(np.abs(x[inside] - (x[a] + x[b]) / 2))]))

    def test_refines_only_around_a_step(self):
        N = R.log_grid(1000)
        start = np.flatnonzero(np.isin(N, R.every_kth_exponent(1000)))
        f = lambda n: 10.0 if n < 300 else 9.0  # noqa: E731   a step of 1 between 290 and 319
        order = refine(N, start, lambda i: f(N[i]), 0.1)
        got = sorted(int(N[i]) for i in order)
        self.assertIn(290, got)
        self.assertIn(319, got)    # the step is located to adjacent candidates
        # away from the step every interval of the start set got exactly one midpoint
        far = [int(N[i]) for i in order[len(start):] if not 218 <= N[i] <= 467]
        self.assertEqual(len(far), sum(1 for a, b in zip(start[:-1], start[1:]) if b - a > 1 and not 218 <= N[a] < 467))

    def test_tolerance_is_strict(self):
        """A midpoint that misses by more than the tolerance splits its interval; by less, it does not."""
        N = np.arange(1, 9)
        line = lambda n: 2.0 - math.log(n) / math.log(8)  # noqa: E731
        for bump, more in ((0.09, False), (0.11, True)):
            f = lambda n, b=bump: line(n) + (b if n == 3 else 0.0)  # noqa: E731
            order = refine(N, [0, 7], lambda i: f(N[i]), 0.1)
            self.assertEqual(order[2], 2)        # first midpoint: N = 3 (log-midpoint of 1 .. 8 is 2.83)
            self.assertEqual(len(order) > 3, more)


class BasePass(unittest.TestCase):
    def test_start_is_every_eighth_exponent(self):
        top = 1000
        want = sorted({max(1, round(top / 1.1 ** k)) for k in range(0, 74, 8)} | {1})
        self.assertEqual(R.every_kth_exponent(top).tolist(), want)
        unique = R.log_grid(top)[::-1]
        self.assertNotEqual(sorted(set(unique[::8].tolist()) | {1}), want)   # not every 8th distinct candidate

    def test_log_grid(self):
        self.assertEqual(R.log_grid(680)[-1], 680)
        self.assertEqual(R.log_grid(680)[0], 1)
        ks = range(0, int(math.ceil(math.log(680) / math.log(1.1))) + 1)
        self.assertEqual(R.log_grid(680).tolist(), sorted({max(1, round(680 / 1.1 ** k)) for k in ks} | {1}))
        self.assertEqual(R.trace_steps(200, 0.05), math.ceil(200 * (1 + math.log(11))))

    def test_order_of_measurement(self):
        s = Formula(lambda n: 5 - 0.7 * math.log(max(n, 1)))
        p = build_profile(s, INST, passes=[R.base_pass("bsb", INST, VALUE)])
        start = R.every_kth_exponent(L1).tolist()
        self.assertEqual(p.order[0], 0)
        self.assertEqual(p.order[1:1 + len(start)], start)        # the start points in ascending order, after row 0
        self.assertEqual(s.calls, p.order)                       # every count measured once, in this order
        self.assertEqual(len(set(s.calls)), len(s.calls))
        self.assertEqual(p.counts.tolist(), sorted(p.order))
        self.assertEqual(p.counts[-1], L1)
        self.assertEqual(p.info["passes"][0]["order"], p.order[1:])
        self.assertEqual(p.energies.shape, (len(p.counts), RUNS))


def improving_then_flat(knee):
    """Falls by 1 per doubling up to the knee, flat beyond."""
    return lambda n: 0.0 if n == 0 else 50.0 - math.log2(min(max(n, 1), knee))


class JumpPass(unittest.TestCase):
    def build(self, f, N_max):
        s = Formula(f)
        p = build_profile(s, INST, passes=[R.base_pass("bsb", INST, VALUE), R.jump_pass(N_max, VALUE)])
        return s, p, p.info["passes"][1]

    def test_skipped_when_flat_at_end(self):
        s, p, j = self.build(improving_then_flat(100), 20000)
        self.assertEqual(j["reason"], "flat_at_end")
        self.assertEqual(p.counts[-1], L1)

    def test_skipped_when_top_not_past_end(self):
        s, p, j = self.build(improving_then_flat(10 ** 9), L1)
        self.assertEqual(j["reason"], "top_not_past_end")

    def test_jumps_then_refines_back(self):
        s, p, j = self.build(improving_then_flat(10 ** 9), 20000)
        self.assertIsNone(j["reason"])
        base_calls = len(p.info["passes"][0]["order"]) + 1
        self.assertEqual(s.calls[base_calls], 20000)              # N_max is the first new call
        self.assertEqual(j["order"][:2], [L1, 20000])            # end (not re-measured), N_max, then midpoints
        cand = R.jump_candidates(L1, 20000)
        self.assertEqual(cand[-1], 20000)
        self.assertTrue(set(j["new"]) <= set(cand.tolist()))
        self.assertEqual(p.counts[-1], 20000)
        # linear in log N here, so one midpoint between end and N_max, nothing more
        self.assertEqual(len(j["new"]), 2)


class ExtendPass(unittest.TestCase):
    def build(self, f, fits, one_script=False):
        s = Formula(f)
        p = build_profile(s, INST, passes=[R.base_pass("bsb", INST, VALUE), R.extend_pass(fits, VALUE, one_script)])
        return s, p, p.info["passes"][1]

    def test_flat_at_end(self):
        _, p, e = self.build(improving_then_flat(100), lambda N: True)
        self.assertEqual(e["reason"], "flat_at_end")
        self.assertEqual(e["calls"], [])

    def test_doublings_until_flat(self):
        knee = 6000
        _, p, e = self.build(improving_then_flat(knee), lambda N: True)
        cand = R.doubling_candidates(L1)
        doublings = [c["N"] for c in e["calls"] if c["phase"] == "doubling"]
        self.assertEqual(doublings, cand[7:7 * (len(doublings) + 1):7].tolist())   # every 7th candidate: one doubling
        self.assertEqual(e["reason"], "flat")
        self.assertGreater(doublings[-2], 0)
        self.assertGreaterEqual(doublings[-2], knee // 2)        # it went on while each doubling gained > 0.1
        self.assertGreaterEqual(doublings[-1], knee)             # and stopped at the first that did not
        self.assertEqual(p.counts[-1], doublings[-1])
        self.assertTrue(all(c["kept"] for c in e["calls"]))

    def test_cut_by_bisection(self):
        limit = 3000                                             # calls up to 3,000 iterations fit 5 s
        s, p, e = self.build(improving_then_flat(10 ** 9), lambda N: N <= limit)
        cand = R.doubling_candidates(L1)
        self.assertEqual(e["reason"], "limit")
        fitting = cand[cand <= limit]
        self.assertEqual(p.counts[-1], fitting[-1])              # the largest candidate that fits
        over = [c["N"] for c in e["calls"] if not c["kept"]]
        self.assertTrue(over and all(n > limit for n in over))
        self.assertFalse(set(over) & set(s.calls))              # a call that does not fit is not made
        phases = [c["phase"] for c in e["calls"]]
        k = phases.index("cut")
        self.assertEqual(phases[k - 1], "doubling")
        self.assertFalse(e["calls"][k - 1]["kept"])              # the cut follows a doubling that did not fit
        self.assertTrue(all(c["kept"] for c in e["calls"] if c["phase"] == "refine"))
        # bisection: the cut probes halve the index interval between the last kept doubling and the one that did not fit
        last_kept = max(i for i, n in enumerate(cand) if n in [c["N"] for c in e["calls"][:k - 1]] or n == L1)
        lo, hi, probes = last_kept, last_kept + 7, []
        while hi - lo > 1:
            mid = (lo + hi) // 2
            probes.append(int(cand[mid]))
            lo, hi = (mid, hi) if cand[mid] <= limit else (lo, mid)
        self.assertEqual([c["N"] for c in e["calls"] if c["phase"] == "cut"], probes)

    def test_nothing_fits(self):
        s, p, e = self.build(improving_then_flat(10 ** 9), lambda N: N <= L1)
        self.assertEqual(e["reason"], "limit")
        self.assertEqual(e["new"], [])
        self.assertEqual([c["phase"] for c in e["calls"]], ["doubling", "cut", "cut"])

    def test_one_script_end_past_limit(self):
        _, p, e = self.build(improving_then_flat(10 ** 9), lambda N: N < L1, one_script=True)
        self.assertEqual(e["reason"], "end_past_limit")
        self.assertEqual(e["calls"], [])
        _, p, e = self.build(improving_then_flat(10 ** 9), lambda N: N < L1)
        self.assertEqual(e["reason"], "limit")                   # the staged rule tries anyway

    def test_doubling_candidates_move_duplicates_up(self):
        c = R.doubling_candidates(3, steps=10)
        self.assertEqual(c[0], 3)
        self.assertTrue(np.all(np.diff(c) >= 1))
        self.assertEqual(c.tolist()[:4], [3, 4, 5, 6])          # round(3.3) = 3 -> 4, round(3.63) = 4 -> 5, ...

    def test_end_drop(self):
        self.assertEqual(end_drop([1, 2, 4, 8], [4.0, 3.0, 2.5, 2.0]), 0.5)   # from N = 4 (nearest 8 / 2) to 8
        self.assertEqual(end_drop([5], [1.0]), 0.0)


class ThreePasses(unittest.TestCase):
    def test_passes_in_sequence(self):
        f = improving_then_flat(10 ** 9)
        s = Formula(f)
        passes = [R.base_pass("sa", INST, VALUE), R.jump_pass(5000, VALUE), R.extend_pass(lambda N: N <= 20000, VALUE)]
        p = build_profile(s, INST, passes=passes)
        names = [r["name"] for r in p.info["passes"]]
        self.assertEqual(names, ["base", "jump", "extend"])
        self.assertEqual(p.info["passes"][0]["top"], L1)
        self.assertEqual(p.info["passes"][1]["top"], 5000)
        self.assertEqual(p.info["passes"][2]["reason"], "limit")
        self.assertLessEqual(p.counts[-1], 20000)
        self.assertGreater(p.counts[-1], 5000)
        self.assertEqual(sorted(s.calls), p.counts.tolist())     # each count once
        new = [r["new"] for r in p.info["passes"]]
        self.assertTrue(max(new[0]) < min(new[1]) and max(new[1]) < min(new[2]))

    def test_runs_must_be_1024(self):
        with tempfile.TemporaryDirectory() as d:
            sampler = long_run(Path(d), [0, 1, 2], np.zeros((3, RUNS)))
            with self.assertRaises(ValueError):
                sampler.sample(1, 100)
            with self.assertRaises(KeyError):
                sampler.sample(3, RUNS)


def long_run(root, checkpoints, rows, name="x", seed=0):
    folder = root / "raw/tabu_runs/mqlib"
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / f"{name}.npy", rows)
    (folder / f"{name}.json").write_text(json.dumps(dict(checkpoints=list(map(int, checkpoints)), config=dict(seed=seed))))
    s = TabuRunsSampler(root)
    s.prepare(R.Instance("mqlib", name, 10, 0.5), seed)
    return s


class Tabu(unittest.TestCase):
    def setUp(self):
        G = [0] + sorted(set(int(round(1.05 ** k)) for k in range(0, 200)))
        self.G = np.asarray(G, np.int64)
        f = lambda n: 30 - 2 * math.log(n) if n < 5000 else 30 - 2 * math.log(5000)  # noqa: E731
        vals = [100.0] + [f(n) for n in self.G[1:]]
        self.rows = np.repeat(np.asarray(vals)[:, None], RUNS, axis=1)

    def test_top_is_first_checkpoint_at_or_past_budget(self):
        for budget in (1000, int(self.G[50]), int(self.G[50]) + 1):
            N = R.tabu_candidates(self.G, budget)
            self.assertEqual(N[0], 1)
            self.assertGreaterEqual(N[-1], budget)
            self.assertLess(N[-2], budget)
        with self.assertRaises(ValueError):
            R.tabu_candidates(self.G, int(self.G[-1]) + 1)

    def test_start_every_eighth_from_top(self):
        N = np.arange(1, 21)
        self.assertEqual(R.tabu_start(N).tolist(), [1, 4, 12, 20])

    def test_selection_equals_builder_and_rows(self):
        with tempfile.TemporaryDirectory() as d:
            s = long_run(Path(d), self.G, self.rows)
            budget = 3000
            idx = R.tabu_selection(self.G, self.rows, budget, VALUE)
            p = build_profile(s, R.Instance("mqlib", "x", 10, 0.5), passes=[R.tabu_pass(s.checkpoints, budget, VALUE)])
            self.assertEqual(self.G[idx].tolist(), p.counts.tolist())
            np.testing.assert_array_equal(self.rows[idx], p.energies)
            self.assertEqual(idx[0], 0)
            self.assertEqual(p.counts[-1], R.tabu_candidates(self.G, budget)[-1])
            self.assertTrue(set(p.counts.tolist()) <= set(self.G.tolist()))

    def test_within_time(self):
        self.assertEqual(R.within_time(5000, 1000.0, 3.0), 1333)
        self.assertEqual(R.within_time(5000, 6000.0, 3.0), 1)


class Value(unittest.TestCase):
    def test_eleventh_lowest_gap(self):
        rng = np.random.default_rng(1)
        E = rng.uniform(-50, 50, RUNS)
        v = R.value(-100.0, 400.0)(E)
        self.assertEqual(v, 1e3 * float(np.sort((E + 100.0) / 400.0)[10]))

    def test_rule_rejects_bad_candidates(self):
        rule = GridRule(name="bad", candidates=lambda end, top: np.array([1, 1, 2]), start=lambda N: N[:1], tolerance=0.1,
                        value=VALUE)
        with self.assertRaises(ValueError):
            build_profile(Formula(lambda n: 1.0), INST, passes=[rule])


if __name__ == "__main__":
    unittest.main()
