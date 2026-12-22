"""Scheduling and execution on constructed inputs: profiles and the gap, the launch order, execution against the rules written
out independently, water-filling against exhaustive search, V-hat against enumeration, the local search's invariants."""
import itertools
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fakes  # noqa: E402

from qubo_portfolio import gap  # noqa: E402
from qubo_portfolio.data.profiles import Profile, at  # noqa: E402
from qubo_portfolio.execution import simulate  # noqa: E402
from qubo_portfolio.scheduling import local_search as ls  # noqa: E402
from qubo_portfolio.scheduling import waterfill  # noqa: E402
from qubo_portfolio.scheduling.problem import RANK, Call, calls, plan_of  # noqa: E402
from qubo_portfolio.scheduling.shared import longest_call  # noqa: E402
from qubo_portfolio.scheduling.sequencing import LaunchOrder  # noqa: E402


class ProfilesAndGap(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.p = Profile(np.array([0, 1, 3, 10]), np.sort(rng.normal(size=(4, 20)), axis=1))

    def test_reading_rule(self):
        p = self.p
        for N in (0, 0.3, 0.999):
            np.testing.assert_array_equal(at(p, N), p.runs[0])
        for i, N in enumerate(p.grid[1:], start=1):
            np.testing.assert_array_equal(at(p, N), p.runs[i])
        for N in (10, 11, 1e6):
            np.testing.assert_array_equal(at(p, N), p.runs[-1])
        t = (np.log(5.0) - np.log(3.0)) / (np.log(10.0) - np.log(3.0))
        np.testing.assert_allclose(at(p, 5), (1 - t) * p.runs[2] + t * p.runs[3], rtol=0, atol=1e-15)
        self.assertEqual(at(p, [[1, 2], [3, 4]]).shape, (2, 2, 20))

    def test_truncation_commutes(self):
        Ns = np.array([0, 0.5, 1, 2, 2.5, 3, 7, 10, 50])
        np.testing.assert_array_equal(at(self.p, Ns)[:, :RANK], at(self.p.lowest(RANK), Ns))

    def test_gap_and_loss(self):
        np.testing.assert_array_equal(gap.gap([-10.0, -5.0, 0.0], -10.0, 20.0), [0.0, 0.25, 0.5])
        self.assertEqual(float(gap.gap([-10.000001], -10.0, 20.0)[0]), 0.0)          # below L_Q by rounding only
        self.assertLess(float(gap.gap([-10.1], -10.0, 20.0)[0]), 0.0)
        with self.assertRaises(ValueError):                                         # every coefficient zero: no gap
            gap.gap([0.0], 0.0, 0.0)
        self.assertEqual(float(gap.loss(0.3, 0.2, 0.7)), 100 * 0.1 / 0.5)
        self.assertEqual(gap.batch_loss([1.0, 3.0, 2.0]), 3.0)


class LaunchOrderTies(unittest.TestCase):
    def batch(self, times):
        """A batch whose planned time of a call is times[(job, device, N)] (F-hat = the time, no iterations)."""
        b = fakes.batch(np.random.default_rng(0), jobs=2, devices=2, configurations=2, margins=False)
        object.__setattr__(b, "planned_ms", lambda j, call: times[(j, call.device, call.N)])
        return b

    def order(self, b, plan):
        return [[(job, c.device, c.N) for job, c in d] for d in LaunchOrder().schedule(plan, b).devices]

    def test_first_calls_first_then_shortest(self):
        b = self.batch({(0, 0, 5): 5.0, (0, 0, 3): 3.0, (1, 0, 4): 4.0, (1, 1, 10): 10.0})
        plan = plan_of({"j0": [Call(0, "c0", 5), Call(0, "c0", 3)], "j1": [Call(0, "c0", 4), Call(1, "c1", 10)]})
        self.assertEqual(self.order(b, plan), [[("j0", 0, 3), ("j1", 0, 4), ("j0", 0, 5)], [("j1", 1, 10)]])

    def test_devices_free_together_give_the_instant_to_the_shortest(self):
        b = self.batch({(0, 0, 2): 2.0, (0, 1, 1): 1.0, (1, 0, 3): 3.0, (1, 1, 5): 5.0})
        plan = plan_of({"j0": [Call(0, "c0", 2), Call(1, "c1", 1)], "j1": [Call(0, "c0", 3), Call(1, "c1", 5)]})
        self.assertEqual(self.order(b, plan), [[("j1", 0, 3), ("j0", 0, 2)], [("j0", 1, 1), ("j1", 1, 5)]])

    def test_equal_times_go_to_the_lower_job(self):
        b = self.batch({(0, 0, 1): 4.0, (1, 0, 2): 4.0})
        plan = plan_of({"j1": [Call(0, "c0", 2)], "j0": [Call(0, "c0", 1)]})
        self.assertEqual(self.order(b, plan), [[("j0", 0, 1), ("j1", 0, 2)], []])

    def test_identical_calls_and_canonical_listing(self):
        b = self.batch({(0, 0, 1): 4.0})
        plan = plan_of({"j0": [Call(0, "c0", 1), Call(0, "c0", 1)]})
        self.assertEqual(calls(plan, "j0"), (Call(0, "c0", 1),) * 2)
        self.assertEqual(plan_of({"j0": [Call(1, "c1", 2), Call(0, "c0", 9)]}), plan_of({"j0": [Call(0, "c0", 9), Call(1, "c1", 2)]}))
        self.assertEqual(list(plan_of({"j0": [Call(1, "c1", 2), Call(0, "c0", 9)]})["j0"]), [Call(0, "c0", 9), Call(1, "c1", 2)])
        self.assertEqual(calls(plan, "absent"), ())
        self.assertEqual(self.order(b, plan), [[("j0", 0, 1), ("j0", 0, 1)], []])


def independent_run(schedule, b, F, s):
    """App. B written out again: scan N downwards instead of the floor formula; a call cut at B keeps its whole blocks."""
    out = []
    for calls_ in schedule.devices:
        clock = schedule.start_ms
        for job, call in calls_:
            j, c = b.jobs.index(job), b.index[call.configuration]
            Fm, sm, g, left = b.F_hat[j, c] * b.margins[c, 0], b.s_hat[j, c] * b.margins[c, 1], int(b.granularity[c]), b.deadline_ms - clock
            if Fm + sm * call.N <= left + 1e-9:
                n = call.N
            elif Fm <= left + 1e-9:
                n = max(m for m in range(0, call.N + 1, g) if m == 0 or Fm + sm * m <= left)
            else:
                n = -1
            read = -1
            if n >= 0:
                if clock + F[j, c] + s[j, c] * n <= b.deadline_ms + 1e-9:
                    read = n
                elif clock + F[j, c] <= b.deadline_ms + 1e-9:
                    read = max(m for m in range(0, n + 1, g) if m == 0 or clock + F[j, c] + s[j, c] * m <= b.deadline_ms)
                clock += F[j, c] + s[j, c] * n
            out.append((job, call, n, read))
    return out


class Execution(unittest.TestCase):
    def test_against_the_rules_written_out(self):
        rng = np.random.default_rng(1)
        launched = resized = cut = skipped = 0
        for _ in range(400):
            b = fakes.batch(rng, jobs=3, devices=2, configurations=3, Bp=float(rng.uniform(20, 80)), B=100.0, granularity=[1, 10, 1])
            plan = plan_of({job: [Call(int(c) % 2, f"c{c}", int(rng.integers(0, 40))) for c in rng.integers(0, 3, rng.integers(1, 4))]
                            for job in b.jobs})
            plan = plan_of({j: [c for c in v if b.accepts[b.index[c.configuration], c.device]] for j, v in plan.items()})
            schedule = LaunchOrder().schedule(plan, b)
            F, s = b.F_hat * rng.uniform(0.7, 1.5, b.F_hat.shape), b.s_hat * rng.uniform(0.7, 1.5, b.s_hat.shape)
            got = [(e.job, e.call, e.N_launched, e.N_read) for e in simulate.run(schedule, b, simulate.Measured(F, s))]
            self.assertEqual(got, independent_run(schedule, b, F, s))
            for job, call, n, r in got:
                launched += n == call.N
                resized += 0 <= n < call.N
                skipped += n < 0
                cut += 0 <= r < n or (n >= 0 and r < 0)
        self.assertTrue(launched and resized and cut and skipped)

    def test_value_of_a_job(self):
        rng = np.random.default_rng(2)
        for _ in range(200):
            draws = [np.sort(rng.normal(size=rng.integers(RANK, 30))) for _ in range(rng.integers(1, 4))]
            self.assertEqual(simulate.value(draws, 9.0), float(np.sort(np.concatenate(draws))[RANK - 1]))
        same = np.sort(rng.normal(size=20))
        self.assertEqual(simulate.value([same, same], 9.0), float(same[5]))       # identical calls count their draws twice
        self.assertEqual(simulate.value([], 9.0), 9.0)
        self.assertEqual(simulate.value([same[:5]], 9.0), 9.0)                    # fewer than RANK draws: the zero assignment


def exhaustive_one_call(b, pred, keep=lambda b, j, c: True):
    """The one-call problem by brute force: every job one call (pair, N) whose planned time fits B' (N = 0 costs its set-up),
    loads within B'; a job with no pair whose set-up fits has no call and regret 0. The smallest largest regret against the
    references over the pairs `keep` admits (a pair whose set-up does not fit at N = 0)."""
    Bp = b.planning_ms
    options, refs = [], []
    for j, job in enumerate(b.jobs):
        opts, best = [], np.inf
        for d, c in b.pairs():
            Fm, sm = b.setup_ms(j, c), b.iteration_ms(j, c)
            n = int(np.floor(max((Bp - Fm) / sm, 0.0)))
            q = pred.value(job, b.configurations[c]).values(n)
            if keep(b, j, c):
                best = min(best, q.min())
            opts += [(d, Fm + sm * N, q[N]) for N in range(len(q)) if Fm + sm * N <= Bp + 1e-9]
        if not opts:
            opts, best = [(0, 0.0, b.zero_values[j])], b.zero_values[j]
        options.append(opts)
        refs.append(best)
    top = np.inf
    for pick in itertools.product(*options):
        load = np.zeros(len(b.devices))
        for d, t, _ in pick:
            load[d] += t
        if (load <= Bp + 1e-9).all():
            top = min(top, max(q - r for (_, _, q), r in zip(pick, refs)))
    return top


def random_one_call(rng, Bp=(15, 60), unfit=0.0):
    """A random batch of 1-3 jobs on 1-2 devices with decreasing curves; with probability `unfit` per job and configuration the
    set-up is made too long for B' and the curve very low (a pair whose value must not count under pairs_that_fit)."""
    K, D = int(rng.integers(1, 4)), int(rng.integers(1, 3))
    b = fakes.batch(rng, jobs=K, devices=D, configurations=int(rng.integers(D, 4)), Bp=float(rng.uniform(*Bp)))
    curves = {}
    for j, job in enumerate(b.jobs):
        for c, conf in enumerate(b.configurations):
            v = fakes.decreasing(rng, int(rng.integers(2, 25)))
            if rng.random() < unfit:
                b.F_hat[j, c] = b.planning_ms * 1.1
                v = v - 0.5
            curves[job, conf] = fakes.FakeValue(v)
    return b, fakes.FakePrediction(curves)


def head(b, pred, j, c):
    """The predicted values of job j on configuration c up to the longest call that fits B' (N = 0 only if none fits)."""
    return pred.value(b.jobs[j], b.configurations[c]).values(int(np.floor(max((b.planning_ms - b.setup_ms(j, c)) / b.iteration_ms(j, c), 0.0))))


def loads_of(b, plan):
    load = np.zeros(len(b.devices))
    for j, job in enumerate(b.jobs):
        for c in calls(plan, job):
            load[c.device] += b.planned_ms(j, c)
    return load


def plan_value(b, pred, level, plan):
    """The batch value of a one-call plan: the largest predicted regret (q-hat at N - b_j; v_j - b_j without a call)."""
    out = []
    for j, job in enumerate(b.jobs):
        cs = calls(plan, job)
        v = b.zero_values[j] if not cs else pred.value(job, cs[0].configuration).values(cs[0].N)[-1]
        out.append(v - level.problem.reference[j])
    return max(out)


REFERENCES = {"all_pairs": (waterfill.all_pairs, lambda b, j, c: True),
              "pairs_that_fit": (waterfill.pairs_that_fit, lambda b, j, c: b.F_hat[j, c] * b.margins[c, 0] <= b.planning_ms + 1e-9)}
lower, run_, written, fixed_ = waterfill.lower_each_device, waterfill.share_as_run, waterfill.share_as_written, waterfill.share_with_margins
COMPOSITIONS = [(), (lower,), (lower, run_), (written,), (written, lower), (run_, lower),
                (lower, written), (written, run_), (run_, written), (lower, lower), (written, written), (run_, run_),
                (written, lower, run_)]


class WaterFilling(unittest.TestCase):
    def test_against_exhaustive_search(self):
        """Theorem 1: the level search (refine=()) attains the smallest largest regret, under either reference rule."""
        rng = np.random.default_rng(3)
        for name, (rule, keep) in REFERENCES.items():
            checked = idle = 0
            for _ in range(200):
                b, pred = random_one_call(rng, unfit=0.15)
                best = exhaustive_one_call(b, pred, keep)
                if not np.isfinite(best):
                    continue
                level = waterfill.level_search(b, pred, rule)
                self.assertAlmostEqual(level.value, best, delta=1e-12, msg=name)
                self.assertTrue((loads_of(b, level.plan) <= b.planning_ms + 1e-9).all())
                self.assertLessEqual(plan_value(b, pred, level, level.plan), level.value + 1e-15)
                planned = waterfill.WaterFilling(rule, refine=()).plan(b, pred)
                self.assertEqual(planned.plan, level.plan)
                self.assertEqual(planned.value, level.value)
                self.assertEqual(sorted(planned.plan), sorted(b.jobs))
                for job in b.jobs:
                    self.assertEqual(len(planned.plan[job]), 0 if job in level.idle else 1)
                idle += len(level.idle)
                checked += 1
            self.assertGreater(checked, 120, name)
            self.assertGreater(idle, 0, name)

    def test_pairs_that_fit(self):
        """pairs_that_fit never uses the value of a pair whose planned set-up exceeds B'; all_pairs does (at N = 0)."""
        rng = np.random.default_rng(9)
        differs = 0
        for _ in range(200):
            b, pred = random_one_call(rng, unfit=0.3)
            fitting = [[b.setup_ms(j, c) <= b.planning_ms + 1e-9 for _, c in b.pairs()] for j in range(len(b.jobs))]
            try:
                level = waterfill.level_search(b, pred, waterfill.pairs_that_fit)
                as_run = waterfill.level_search(b, pred, waterfill.all_pairs)
            except RuntimeError:
                continue
            for j, job in enumerate(b.jobs):
                if not any(fitting[j]):
                    self.assertIn(job, level.idle)
                    self.assertEqual(level.problem.reference[j], b.zero_values[j])
                    continue
                kept = [head(b, pred, j, c).min() for (_, c), ok in zip(b.pairs(), fitting[j]) if ok]
                if job not in level.idle:
                    self.assertEqual(level.problem.reference[j], min(kept))
                    for ok, m in zip(fitting[j], level.problem.running_min[j]):
                        self.assertEqual(len(m) > 0, ok)
                if job not in as_run.idle:
                    every = min(head(b, pred, j, c).min() for _, c in b.pairs())
                    self.assertEqual(as_run.problem.reference[j], every)
                    differs += every < min(kept)
            for refine in ((), (lower,), (written,)):
                plan = waterfill.WaterFilling(waterfill.pairs_that_fit, refine).plan(b, pred).plan
                for j, job in enumerate(b.jobs):
                    for call in calls(plan, job):
                        self.assertTrue(fitting[j][b.pairs().index((call.device, b.index[call.configuration]))])
        self.assertGreater(differs, 10)

    def test_idle_job(self):
        rng = np.random.default_rng(4)
        b = fakes.batch(rng, jobs=2, devices=1, configurations=1, Bp=30.0)
        b.F_hat[1, 0] = 100.0                                   # job 1's set-up cannot fit B'
        pred = fakes.FakePrediction({(job, "c0"): fakes.FakeValue(fakes.decreasing(rng, 20)) for job in b.jobs})
        level = waterfill.level_search(b, pred)
        self.assertEqual(level.idle, frozenset({"j1"}))
        self.assertEqual((level.plan["j1"], level.device["j1"], level.problem.reference[1]), ((), 0, b.zero_values[1]))
        for refine in ((), (lower,), (written,)):
            self.assertEqual(len(waterfill.WaterFilling(refine=refine).plan(b, pred).plan["j1"]), 0)
        self.assertEqual(len(waterfill.WaterFilling().plan(b, pred).plan["j1"]), 1)   # as run: ShareSpareTime gives it a call

    def test_refinements(self):
        """Per rule, in every composition: no rule raises the batch value (share_as_run only on a plan within B' without idle
        jobs: it gives an idle job a call, and on a plan over B' its shares shrink); lower_each_device and share_as_written keep
        loads within B'; share_as_run exceeds B' on some batches (the bug); one call per job at most, on an admissible pair."""
        rng = np.random.default_rng(5)
        checked, exceeded, lowered = 0, 0, 0
        for _ in range(150):
            b, pred = random_one_call(rng, Bp=(15, 80), unfit=0.1)
            for name, (rule, _) in REFERENCES.items():
                try:
                    level = waterfill.level_search(b, pred, rule)
                except RuntimeError:
                    continue
                for refine in COMPOSITIONS:
                    plan = level.plan
                    for r in refine:
                        out = r(plan, level, b, pred)
                        self.assertEqual(sorted(out), sorted(b.jobs))
                        for j, job in enumerate(b.jobs):
                            self.assertLessEqual(len(out[job]), 1)
                            for c in out[job]:
                                self.assertTrue(b.accepts[b.index[c.configuration], c.device])
                        within = bool((loads_of(b, plan) <= b.planning_ms + 1e-9).all())
                        if not (r is run_ and (level.idle or not within)):
                            self.assertLessEqual(plan_value(b, pred, level, out), plan_value(b, pred, level, plan) + 1e-12,
                                                 f"{name} {[f.__name__ for f in refine]} at {r.__name__}")
                        if r is not run_ and within:
                            self.assertTrue((loads_of(b, out) <= b.planning_ms + 1e-6).all(), f"{r.__name__}")
                        if r is run_:
                            exceeded += bool((loads_of(b, out) > b.planning_ms + 1e-6).any())
                        if r is lower and out != plan:
                            lowered += 1
                        plan = out
                    self.assertEqual(waterfill.WaterFilling(rule, refine).plan(b, pred).plan, plan)
                    checked += 1
        self.assertGreater(checked, 2000)
        self.assertGreater(exceeded, 0)
        self.assertGreater(lowered, 0)

    def test_lower_each_device_as_run(self):
        """On the plan at the common level, lower_each_device = the run's step: every device's jobs take Needs at the device's
        lowest level up to the common one, unconditionally."""
        rng = np.random.default_rng(10)
        changed = 0
        for _ in range(200):
            b, pred = random_one_call(rng, Bp=(15, 80))
            try:
                level = waterfill.level_search(b, pred)
            except RuntimeError:
                continue
            prob, z = level.problem, level.problem.levels
            top = level.index
            self.assertAlmostEqual(z[top], level.value, delta=1e-12)   # the level, and the largest regret at it
            want = {}
            for d in sorted(set(level.device.values())):
                mine = [j for j, job in enumerate(b.jobs) if level.device[job] == d]
                i = waterfill.lowest(lambda i: sum(waterfill.needs(prob, b, z[i])[0][mine[::-1], d], 0.0) <= b.planning_ms + 1e-9, 0, top) or 0
                _, pair, N = waterfill.needs(prob, b, z[i])
                for j in mine:
                    want[b.jobs[j]] = () if prob.idle[j] else (Call(d, b.configurations[b.pairs()[pair[j, d]][1]], int(N[j, d])),)
            got = waterfill.lower_each_device(level.plan, level, b, pred)
            self.assertEqual(got, want)
            changed += got != level.plan
        self.assertGreater(changed, 10)

    def test_as_written(self):
        rng = np.random.default_rng(5)
        checked = 0
        for _ in range(150):
            b, pred = random_one_call(rng)
            try:
                level = waterfill.level_search(b, pred, waterfill.pairs_that_fit)
            except RuntimeError:
                continue
            shared = waterfill.share_as_written(level.plan, level, b, pred)
            for job in b.jobs:
                if not level.plan[job]:
                    self.assertEqual(shared[job], ())
                    continue
                (before,), (f,) = level.plan[job], shared[job]
                self.assertEqual((f.device, f.configuration), (before.device, before.configuration))
                self.assertGreaterEqual(f.N, before.N)
                curve = pred.value(job, f.configuration)
                self.assertLessEqual(curve.values(f.N)[-1], curve.values(before.N)[-1])
            self.assertTrue((loads_of(b, shared) <= b.planning_ms + 1e-6).all())
            self.assertEqual(waterfill.WaterFilling(waterfill.pairs_that_fit, (written,)).plan(b, pred).plan, shared)
            checked += 1
        self.assertGreater(checked, 80)

    def test_even_share_by_hand(self):
        b = fakes.batch(np.random.default_rng(6), jobs=2, devices=1, configurations=1, Bp=100.0)
        b.F_hat[:], b.s_hat[:], b.margins[:] = 10.0, 1.0, 1.0
        pred = fakes.FakePrediction({(job, "c0"): fakes.FakeValue(np.linspace(1.0, 0.0, 200)) for job in b.jobs})
        level = waterfill.level_search(b, pred, waterfill.pairs_that_fit)
        shared = waterfill.share_as_written(level.plan, level, b, pred)
        self.assertEqual([c.N for job in b.jobs for c in shared[job]], [40, 40])   # each a share of 50 ms: 10 set-up + 40 x 1 ms

    def test_share_as_run_exceeds_planning_time(self):
        """The documented bug: share_as_run sizes the call at the point estimates, so with margins its planned time exceeds B'."""
        b = fakes.batch(np.random.default_rng(6), jobs=1, devices=1, configurations=1, Bp=100.0)
        b.F_hat[:], b.s_hat[:], b.margins[:] = 10.0, 1.0, 1.3
        pred = fakes.FakePrediction({("j0", "c0"): fakes.FakeValue(np.linspace(1.0, 0.0, 200))})
        level = waterfill.level_search(b, pred)
        self.assertEqual(level.plan["j0"], (Call(0, "c0", 66),))                    # 13 + 66 x 1.3 = 98.8 <= 100
        self.assertEqual(waterfill.share_as_run(level.plan, level, b, pred)["j0"], (Call(0, "c0", 90),))  # 10 + 90 = 100
        self.assertGreater(loads_of(b, waterfill.WaterFilling().plan(b, pred).plan)[0], b.planning_ms)   # 13 + 117 = 130
        self.assertEqual(waterfill.WaterFilling(refine=(written,)).plan(b, pred).plan["j0"], (Call(0, "c0", 66),))

    def test_with_margins_regression_by_hand(self):
        """Design note 12, WF4: B' 100 ms, set-up 10, 1 ms per iteration, margins 1.3: as run 90 iterations (130 planned ms),
        corrected 66 (98.8)."""
        b = fakes.batch(np.random.default_rng(6), jobs=1, devices=1, configurations=1, Bp=100.0)
        b.F_hat[:], b.s_hat[:], b.margins[:] = 10.0, 1.0, 1.3
        pred = fakes.FakePrediction({("j0", "c0"): fakes.FakeValue(np.linspace(1.0, 0.0, 200))})
        level = waterfill.level_search(b, pred)
        self.assertEqual(waterfill.share_as_run(level.plan, level, b, pred)["j0"], (Call(0, "c0", 90),))
        fixed = waterfill.share_with_margins(level.plan, level, b, pred)
        self.assertEqual(fixed["j0"], (Call(0, "c0", 66),))
        self.assertAlmostEqual(loads_of(b, fixed)[0], 98.8, places=9)
        self.assertEqual(waterfill.WaterFilling(refine=(lower, fixed_)).plan(b, pred).plan, fixed)

    def test_with_margins_equal_to_as_run_without_margins(self):
        rng = np.random.default_rng(21)
        for _ in range(200):
            b, pred = random_one_call(rng)
            b.margins[:] = 1.0
            try:
                level = waterfill.level_search(b, pred)
            except RuntimeError:
                continue
            plan = waterfill.lower_each_device(level.plan, level, b, pred)
            self.assertEqual(waterfill.share_with_margins(plan, level, b, pred), waterfill.share_as_run(plan, level, b, pred))

    def test_with_margins_keeps_the_level_and_fits(self):
        """On feasible inputs without idle jobs: the corrected plans fit B' (with margins), every job keeps a call, and the largest
        predicted regret recomputed from the returned calls is at most the level (the exhaustive optimum under all_pairs)."""
        rng = np.random.default_rng(22)
        checked = 0
        for _ in range(300):
            b, pred = random_one_call(rng, unfit=0.15)
            b.margins[:, 0] = rng.uniform(1.0, 1.6, len(b.configurations))     # unequal set-up and per-iteration margins
            b.margins[:, 1] = rng.uniform(1.0, 1.3, len(b.configurations))
            for name, reference in (("corrected", waterfill.all_pairs), ("refined", waterfill.pairs_that_fit)):
                try:
                    level = waterfill.level_search(b, pred, reference)
                except RuntimeError:
                    continue
                if level.idle:
                    continue
                plan = waterfill.WaterFilling(reference, (lower, fixed_)).plan(b, pred).plan
                self.assertTrue((loads_of(b, plan) <= b.planning_ms + waterfill.LOAD_TOL).all(), name)
                self.assertTrue(all(len(plan[job]) == 1 for job in b.jobs), name)
                self.assertLessEqual(plan_value(b, pred, level, plan), level.value + waterfill.LEVEL_TOL, name)
                if name == "corrected":
                    self.assertLessEqual(plan_value(b, pred, level, plan), exhaustive_one_call(b, pred) + waterfill.LEVEL_TOL)
                checked += 1
        self.assertGreater(checked, 300)

    def test_with_margins_set_up_eligibility(self):
        """A configuration whose set-up fits the share only at the point estimate: as run may switch to it, corrected may not."""
        b = fakes.batch(np.random.default_rng(23), jobs=1, devices=1, configurations=2, Bp=100.0)
        b.accepts[:] = True
        b.F_hat[0], b.s_hat[0], b.margins[:] = (10.0, 60.0), (1.0, 1.0), ((1.0, 1.0), (2.0, 1.0))  # c1: 60 ms point, 120 planned
        pred = fakes.FakePrediction({("j0", "c0"): fakes.FakeValue(np.linspace(0.9, 0.5, 200)),
                                 ("j0", "c1"): fakes.FakeValue(np.linspace(0.4, 0.1, 200))})       # c1 better at every N
        level = waterfill.level_search(b, pred)
        self.assertEqual(level.plan["j0"][0].configuration, "c0")                              # c1's planned set-up does not fit
        self.assertEqual(waterfill.share_as_run(level.plan, level, b, pred)["j0"][0].configuration, "c1")
        self.assertEqual(waterfill.share_with_margins(level.plan, level, b, pred)["j0"], (Call(0, "c0", 90),))

    def test_with_margins_capped_job_gives_time_back(self):
        """Two jobs on one device, both curves short enough to leave spare time: job 0 (end 5) is capped first and keeps only
        what its 5 iterations need at planned times (12 + 6 = 18 ms); the time it gives back goes to job 1, capped at its end 49
        (12 + 58.8 = 70.8 ms). Total 88.8 <= 100."""
        b = fakes.batch(np.random.default_rng(24), jobs=2, devices=1, configurations=1, Bp=100.0)
        b.F_hat[:], b.s_hat[:], b.margins[:] = 10.0, 1.0, 1.2
        pred = fakes.FakePrediction({("j0", "c0"): fakes.FakeValue(np.linspace(0.5, 0.4, 6)), ("j1", "c0"): fakes.FakeValue(np.linspace(0.9, 0.1, 50))})
        level = waterfill.level_search(b, pred)
        plan = waterfill.share_with_margins(level.plan, level, b, pred)
        self.assertEqual((plan["j0"], plan["j1"]), ((Call(0, "c0", 5),), (Call(0, "c0", 49),)))
        self.assertAlmostEqual(loads_of(b, plan)[0], 88.8, places=9)

    def test_default_is_the_run(self):
        d = waterfill.WaterFilling()
        self.assertEqual((d.reference, d.refine), (waterfill.all_pairs, (lower, run_)))


def enumerate_expected_max(regrets, weights):
    """E[max_j Z_j] over every combination of the jobs' possible profiles."""
    total = 0.0
    for pick in itertools.product(*[range(len(w)) for w in weights]):
        total += math.prod(w[l] for w, l in zip(weights, pick)) * max(r[l] for r, l in zip(regrets, pick))
    return total


class LocalSearch(unittest.TestCase):
    def test_kth_with_against_a_merge(self):
        rng = np.random.default_rng(5)
        for _ in range(100):
            P = np.sort(np.round(rng.normal(size=(3, RANK)), 1), axis=1)
            W = np.sort(np.round(rng.normal(size=(3, 4, RANK)), 1), axis=2)
            want = np.array([[np.sort(np.r_[P[l], W[l, c]])[RANK - 1] for c in range(4)] for l in range(3)])
            np.testing.assert_array_equal(ls.kth_with(P, W), want)

    def test_expected_max_against_enumeration(self):
        rng = np.random.default_rng(6)
        objective = ls.ExpectedMax()
        for _ in range(300):
            J = int(rng.integers(1, 5))
            weights = [rng.dirichlet(np.ones(rng.integers(1, 4))) for _ in range(J)]
            regrets = [np.round(rng.normal(size=len(w)), 1) for w in weights]     # rounded: ties between jobs
            curve = objective.others([(r, w) for r, w in zip(regrets[1:], weights[1:])])
            R = np.round(rng.normal(size=(5, len(weights[0]))), 1)
            got = objective.value(curve, R, weights[0])
            for i in range(5):
                self.assertAlmostEqual(got[i], enumerate_expected_max([R[i], *regrets[1:]], weights), delta=1e-12)

    def setup_batch(self, rng, K, D):
        b = fakes.batch(rng, jobs=K, devices=D, configurations=int(rng.integers(D, 4)), Bp=float(rng.uniform(40, 120)))
        profiles = {job: fakes.profiles_for(rng, b) for job in b.jobs}
        curves = {(job, c): fakes.FakeValue(profiles[job].weights @ profiles[job].draws[c][:, :, RANK - 1]) for job in b.jobs for c in b.configurations}
        return b, fakes.FakePrediction(curves, profiles)

    def plan_value(self, b, pred, chosen):
        """V-hat of a plan by enumeration, the pooled values read from the possible profiles directly."""
        regrets, weights = [], []
        for j, job in enumerate(b.jobs):
            x = ls.job_state(b, j, pred.possible_profiles(job))
            P = pred.possible_profiles(job)
            if chosen[job]:
                v = np.array([np.sort(np.concatenate([P.lowest(c.configuration, [c.N])[l, 0] for c in chosen[job]]))[RANK - 1] for l in range(len(P.weights))])
            else:
                v = np.full(len(P.weights), b.zero_values[j])
            regrets.append(v - x.reference)
            weights.append(P.weights)
        return enumerate_expected_max(regrets, weights)

    def test_search_invariants(self):
        rng = np.random.default_rng(7)
        for transfer in (True, False):
            for _ in range(40):
                b, pred = self.setup_batch(rng, int(rng.integers(1, 4)), int(rng.integers(1, 3)))
                info = ls.LocalSearch(transfer=transfer).plan(b, pred)
                plan = info.plan
                load = np.zeros(len(b.devices))
                for j, job in enumerate(b.jobs):
                    self.assertGreaterEqual(len(plan[job]), 1)
                    for c in calls(plan, job):
                        load[c.device] += b.planned_ms(j, c)
                self.assertTrue((load <= b.planning_ms + 1e-6).all())
                chosen = {job: calls(plan, job) for job in b.jobs}
                self.assertAlmostEqual(info.value, self.plan_value(b, pred, chosen), delta=1e-12)
                states = [ls.job_state(b, j, pred.possible_profiles(job)) for j, job in enumerate(b.jobs)]
                start = waterfill.WaterFilling(refine=(lower,)).plan(b, pred).plan
                repaired = {job: [x.calls[a] for a in S] for job, x, S in zip(b.jobs, states, ls.repair(states, start, b))}
                self.assertLessEqual(info.value, self.plan_value(b, pred, repaired) + 1e-12)
                info2 = ls.LocalSearch(transfer=transfer).plan(b, pred)
                again = info2.plan
                self.assertEqual(again, plan)
                self.assertEqual(info2.value, info.value)

    def test_candidates(self):
        self.assertEqual(ls.lengths(0).tolist(), [0])
        self.assertEqual(ls.lengths(10).tolist(), [0, 1, 2, 3, 5, 8, 10])
        rng = np.random.default_rng(8)
        b, pred = self.setup_batch(rng, 1, 1)
        x = ls.job_state(b, 0, pred.possible_profiles("j0"))
        self.assertTrue(all(x.t <= b.planning_ms + 1e-9))
        self.assertTrue(any(c.N == 0 for c in x.calls))
        self.assertEqual(x.S, [])

    def test_dominance_pruning(self):
        """Per pair, the candidates kept are, in order, the lengths no shorter kept one dominates (every draw of every possible
        profile no higher, up to 1e-12); written out draw by draw."""
        rng = np.random.default_rng(17)
        dropped = 0
        for _ in range(60):
            b, pred = self.setup_batch(rng, 1, int(rng.integers(1, 3)))
            P = pred.possible_profiles("j0")
            for r in range(P.weights.size):                      # plateaus, so that some longer calls are dominated
                for conf in b.configurations:
                    P.draws[conf][r, 5:12] = P.draws[conf][r, 5]
            x = ls.job_state(b, 0, P)
            for d, c in b.pairs():
                conf = b.configurations[c]
                if b.setup_ms(0, c) > b.planning_ms + 1e-9:
                    continue
                n_cap = max(0, min(longest_call(b.planning_ms, b.setup_ms(0, c), b.iteration_ms(0, c)), P.end(conf)))
                T, kept = P.lowest(conf, ls.lengths(n_cap)), []
                for q, N in enumerate(ls.lengths(n_cap)):
                    if not any(all(T[l, p, r] <= T[l, q, r] + 1e-12 for l in range(T.shape[0]) for r in range(RANK)) for p in kept):
                        kept.append(q)
                want = [int(ls.lengths(n_cap)[q]) for q in kept]
                self.assertEqual([y.N for y in x.calls if (y.device, y.configuration) == (d, conf)], want)
                dropped += len(ls.lengths(n_cap)) - len(kept)
        self.assertGreater(dropped, 20)

    def random_batch(self, rng, unfit=0.0):
        """setup_batch with, per job and configuration with probability `unfit`, a planned set-up over B' and draws lowered by
        0.3 (a pair whose value at N = 0 can set the reference under all_pairs)."""
        K, D = int(rng.integers(1, 4)), int(rng.integers(1, 3))
        b, pred = self.setup_batch(rng, K, D)
        profiles = {job: pred.possible_profiles(job) for job in b.jobs}
        for j, job in enumerate(b.jobs):
            for c, conf in enumerate(b.configurations):
                if rng.random() < unfit:
                    b.F_hat[j, c] = b.planning_ms * 1.05
                    profiles[job].draws[conf] = profiles[job].draws[conf] - 0.3
        curves = {(job, c): fakes.FakeValue(profiles[job].weights @ profiles[job].draws[c][:, :, RANK - 1]) for job in b.jobs for c in b.configurations}
        return b, fakes.FakePrediction(curves, profiles)

    def test_repair_returns_the_choice(self):
        """Repair leaves the states unchanged and returns per job candidates of the job; the first ones of each job are of the
        start's pairs with at most its N; the device loads of the result fit B' (calls scaled by B' / load, free time)."""
        rng = np.random.default_rng(11)
        filled = scaled = 0
        for _ in range(150):
            b, pred = self.random_batch(rng, unfit=0.1)
            for start_planner in (waterfill.WaterFilling(refine=(lower,)), waterfill.WaterFilling(), None):
                try:
                    start = {job: () for job in b.jobs} if start_planner is None else start_planner.plan(b, pred).plan
                except RuntimeError:
                    continue
                states = [ls.job_state(b, j, pred.possible_profiles(job)) for j, job in enumerate(b.jobs)]
                chosen = ls.repair(states, start, b)
                self.assertEqual(len(chosen), len(b.jobs))
                self.assertTrue(all(x.S == [] for x in states))
                for j, (x, S) in enumerate(zip(states, chosen)):
                    starts = calls(start, b.jobs[j])
                    self.assertLessEqual(len(S), max(1, len(starts)))
                    self.assertTrue(all(0 <= a < len(x.calls) for a in S))
                    if len(S) >= 2:                     # only Repair's first part keeps several: each of a start's pair
                        for a in S:
                            y = x.calls[a]
                            self.assertTrue(any((y.device, y.configuration, True) == (c.device, c.configuration, y.N <= c.N) for c in starts))
                    filled += bool(S) and not starts
                scaled += bool((loads_of(b, start) > b.planning_ms + 1e-9).any())
                self.assertTrue((ls.device_loads(states, len(b.devices), chosen) <= b.planning_ms + 1e-6).all())
                for x, S in zip(states, chosen):
                    x.set(S)
                np.testing.assert_array_equal(ls.device_loads(states, len(b.devices)), ls.device_loads(states, len(b.devices), chosen))
        self.assertGreater(scaled, 10)
        self.assertGreater(filled, 0)

    def test_default_is_the_run(self):
        """LocalSearch() = the run's: start all_pairs, lowered, before sharing; candidates' reference all_pairs; the same plans as
        the explicit binding."""
        d = ls.LocalSearch()
        self.assertIs(d.reference, waterfill.all_pairs)
        self.assertIsInstance(d.start, waterfill.WaterFilling)
        self.assertIs(d.start.reference, waterfill.all_pairs)
        self.assertEqual(d.start.refine, (lower,))
        self.assertIs(d.transfer, True)
        rng = np.random.default_rng(12)
        for _ in range(30):
            b, pred = self.random_batch(rng, unfit=0.1)
            explicit = ls.LocalSearch(waterfill.WaterFilling(waterfill.all_pairs, (waterfill.lower_each_device,)),
                                      reference=waterfill.all_pairs)
            try:
                a = ls.LocalSearch().plan(b, pred)
            except RuntimeError:
                continue
            c = explicit.plan(b, pred)
            self.assertEqual((a.plan, a.value, a.job_values, a.counts), (c.plan, c.value, c.job_values, c.counts))

    def fitting_case(self):
        """One job, one device, two configurations: c0 fits B', c1's planned set-up does not, and c1's value at N = 0 is below
        every value of c0 in every possible profile."""
        b = fakes.batch(np.random.default_rng(13), jobs=1, devices=1, configurations=2, Bp=50.0)
        b.accepts[:] = True
        b.F_hat[0], b.s_hat[0], b.margins[:] = (5.0, 80.0), (1.0, 1.0), 1.0
        rng = np.random.default_rng(14)
        P = fakes.profiles_for(rng, b, L=3, end=30)
        P.draws["c1"] = np.sort(rng.uniform(0.0, 0.01, P.draws["c1"].shape), axis=2)
        P.draws["c0"] = P.draws["c0"] + 0.2
        curves = {("j0", c): fakes.FakeValue(P.weights @ P.draws[c][:, :, RANK - 1]) for c in b.configurations}
        return b, fakes.FakePrediction(curves, {"j0": P}), P

    def test_pairs_that_fit_candidates(self):
        """pairs_that_fit never uses the value of a pair whose planned set-up exceeds B' (here it would set the reference);
        all_pairs does, at n_cap = 0; the candidates themselves are the same under both rules."""
        b, pred, P = self.fitting_case()
        n0 = longest_call(b.planning_ms, b.setup_ms(0, 0), b.iteration_ms(0, 0))
        fit = ls.job_state(b, 0, P, waterfill.pairs_that_fit)
        run = ls.job_state(b, 0, P)
        np.testing.assert_array_equal(fit.reference, P.best_single("c0", min(n0, P.end("c0"))))
        np.testing.assert_array_equal(run.reference, np.minimum(fit.reference, P.best_single("c1", 0)))
        self.assertTrue((run.reference < fit.reference).all())
        self.assertEqual(fit.calls, run.calls)
        self.assertTrue(all(c.configuration == "c0" for c in fit.calls))
        a = ls.LocalSearch(reference=waterfill.pairs_that_fit).plan(b, pred)
        c = ls.LocalSearch().plan(b, pred)
        self.assertEqual(a.plan, c.plan)                          # one job alone: the same calls, other regrets
        self.assertLess(a.job_values["j0"], c.job_values["j0"])
        b.F_hat[0, 0] = 80.0                                      # no pair fits: the reference is the value without a call
        none = ls.job_state(b, 0, P, waterfill.pairs_that_fit)
        np.testing.assert_array_equal(none.reference, np.full(3, b.zero_values[0]))
        self.assertEqual(len(none.calls), 0)

    def test_pairs_that_fit_candidates_random(self):
        """On random batches with unfit pairs: the pairs_that_fit reference = the minimum over the fitting pairs only (written out
        with the local search's old formula of the longest call); the search stays feasible."""
        rng = np.random.default_rng(15)
        differs = 0
        for _ in range(80):
            b, pred = self.random_batch(rng, unfit=0.3)
            for j, job in enumerate(b.jobs):
                P = pred.possible_profiles(job)
                want, every = np.full(len(P.weights), np.inf), np.full(len(P.weights), np.inf)
                for _, c in b.pairs():
                    F, s, Bp = b.setup_ms(j, c), b.iteration_ms(j, c), b.planning_ms
                    n_cap = max(0, min(int(np.floor((Bp - F) / s)) if Bp >= F + s else 0, P.end(b.configurations[c])))
                    v = P.best_single(b.configurations[c], n_cap)
                    every = np.minimum(every, v)
                    if F <= Bp + 1e-9:
                        want = np.minimum(want, v)
                if not np.isfinite(want).all():
                    want = np.full(len(P.weights), b.zero_values[j])
                np.testing.assert_array_equal(ls.job_state(b, j, P, waterfill.pairs_that_fit).reference, want)
                np.testing.assert_array_equal(ls.job_state(b, j, P).reference, every)
                differs += bool((every < want).any())
            try:
                plan = ls.LocalSearch(reference=waterfill.pairs_that_fit).plan(b, pred)
            except RuntimeError:
                continue
            self.assertTrue(np.isfinite(plan.value))
            self.assertTrue((loads_of(b, plan.plan) <= b.planning_ms + 1e-6).all())
        self.assertGreater(differs, 5)


class LongestCall(unittest.TestCase):
    @staticmethod
    def waterfill_formula(B, F, s):
        return int(np.floor(max((B - F) / s, 0.0)))

    @staticmethod
    def local_search_formula(B, F, s):
        return int(np.floor((B - F) / s)) if B >= F + s else 0

    def check(self, B, F, s):
        n = longest_call(B, F, s)
        self.assertEqual(n, self.waterfill_formula(B, F, s))
        if B < F + s and (B - F) / s >= 1:      # the one way the two old formulas can differ: a last-bit boundary
            self.assertEqual((n, self.local_search_formula(B, F, s)), (1, 0))
            return 1
        self.assertEqual(n, self.local_search_formula(B, F, s))
        return 0

    def test_against_both_old_formulas(self):
        rng = np.random.default_rng(16)
        boundary = 0
        for _ in range(20000):
            F, s = float(rng.uniform(0, 50)), float(10 ** rng.uniform(-6, 2))
            for B in (float(rng.uniform(0, 500)), F + s, np.nextafter(F + s, np.inf), np.nextafter(F + s, -np.inf), F,
                      F + 7 * s, np.nextafter(F + 7 * s, -np.inf), F - 1.0, 0.0):
                boundary += self.check(float(B), F, s)
        self.assertLess(boundary, 200)

    def test_cases(self):
        self.assertEqual(longest_call(15.0, 5.0, 1.0), 10)
        self.assertEqual(longest_call(6.0, 5.0, 1.0), 1)        # B' exactly F + s
        self.assertEqual(longest_call(5.0, 5.0, 1.0), 0)        # the set-up alone
        self.assertEqual(longest_call(4.0, 5.0, 1.0), 0)        # F > B'
        self.assertEqual(longest_call(-3.0, 5.0, 1.0), 0)
        self.assertEqual(longest_call(1.0, 0.0, 1e-300), self.waterfill_formula(1.0, 0.0, 1e-300))   # s tiny
        self.assertGreater(longest_call(1.0, 0.0, 1e-300), 10 ** 299)
        self.assertIsInstance(longest_call(np.float64(9.0), np.float64(1.0), np.float64(2.0)), int)


if __name__ == "__main__":
    unittest.main()
