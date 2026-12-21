"""Scheduling and execution on constructed inputs: profiles and the gap, the launch order, execution against the rules written
out independently, water-filling against exhaustive search, V-hat against enumeration, the local search's invariants."""
import itertools
import math
import sys
import unittest
from collections import Counter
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
        np.testing.assert_array_equal(gap.gap([3.0], 0.0, 0.0), [0.0])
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
        self.assertEqual(calls(plan, "j0"), [Call(0, "c0", 1)] * 2)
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
            for job in plan:
                plan[job] = {c: n for c, n in plan[job].items() if b.accepts[b.index[c.configuration], c.device]}
            plan = {j: Counter(v) for j, v in plan.items()}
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


def exhaustive_one_call(b, pred):
    """The one-call problem by brute force: every job one call (pair, N) whose planned time fits B' (N = 0 costs its set-up),
    loads within B'; the smallest largest regret against the references of water-filling."""
    Bp = b.planning_ms
    options, refs = [], []
    for j, job in enumerate(b.jobs):
        opts, best = [], np.inf
        for d, c in b.pairs():
            Fm, sm = b.setup_ms(j, c), b.iteration_ms(j, c)
            n = int(np.floor(max((Bp - Fm) / sm, 0.0)))
            q = pred.curves(job, b.configurations[c]).head(n)
            best = min(best, q.min())
            opts += [(d, Fm + sm * N, q[N]) for N in range(len(q)) if Fm + sm * N <= Bp + 1e-9]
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


class WaterFilling(unittest.TestCase):
    def test_against_exhaustive_search(self):
        rng = np.random.default_rng(3)
        checked = 0
        for _ in range(150):
            K, D = int(rng.integers(1, 4)), int(rng.integers(1, 3))
            b = fakes.batch(rng, jobs=K, devices=D, configurations=int(rng.integers(D, 4)), Bp=float(rng.uniform(15, 60)))
            pred = fakes.Prediction({(job, c): fakes.Curve(fakes.decreasing(rng, int(rng.integers(2, 25)))) for job in b.jobs for c in b.configurations})
            best = exhaustive_one_call(b, pred)
            if not np.isfinite(best):
                continue
            rows, prob, ref, value = waterfill.solve(b, pred)
            self.assertFalse(prob.idle.any())
            self.assertAlmostEqual(value, best, delta=1e-12)
            load = np.zeros(D)
            for j, d, p, N, t in rows:
                load[d] += t
                self.assertLessEqual(prob.best_so_far[j][p][N] - ref[j], value + 1e-15)
            self.assertTrue((load <= b.planning_ms + 1e-9).all())
            plan, _, info = waterfill.WaterFilling().plan(b, pred)
            self.assertEqual(sorted(plan), sorted(b.jobs))
            self.assertTrue(all(sum(plan[j].values()) == 1 for j in plan))
            checked += 1
        self.assertGreater(checked, 80)

    def test_idle_job(self):
        rng = np.random.default_rng(4)
        b = fakes.batch(rng, jobs=2, devices=1, configurations=1, Bp=30.0)
        b.F_hat[1, 0] = 100.0                                   # job 1's set-up cannot fit B'
        pred = fakes.Prediction({(job, "c0"): fakes.Curve(fakes.decreasing(rng, 20)) for job in b.jobs})
        rows, prob, ref, value = waterfill.solve(b, pred)
        self.assertTrue(prob.idle[1] and not prob.idle[0])
        self.assertEqual([r for r in rows if r[0] == 1][0][3:], (0, 0.0))
        plan, _, _ = waterfill.WaterFilling(share_spare_time=False).plan(b, pred)
        self.assertEqual(sum(plan["j1"].values()), 0)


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
        curves = {(job, c): fakes.Curve(profiles[job].weights @ profiles[job].draws[c][:, :, RANK - 1]) for job in b.jobs for c in b.configurations}
        return b, fakes.Prediction(curves, profiles)

    def plan_value(self, b, pred, chosen):
        """V-hat of a plan by enumeration, the pooled values read from the possible profiles directly."""
        regrets, weights = [], []
        for j, job in enumerate(b.jobs):
            x = ls.candidates(b, j, pred.possible_profiles(job))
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
                plan, _, info = ls.LocalSearch(transfer=transfer).plan(b, pred)
                load = np.zeros(len(b.devices))
                for j, job in enumerate(b.jobs):
                    self.assertGreaterEqual(sum(plan[job].values()), 1)
                    for c in calls(plan, job):
                        load[c.device] += b.planned_ms(j, c)
                self.assertTrue((load <= b.planning_ms + 1e-6).all())
                chosen = {job: calls(plan, job) for job in b.jobs}
                self.assertAlmostEqual(info.value, self.plan_value(b, pred, chosen), delta=1e-12)
                jobs = [ls.candidates(b, j, pred.possible_profiles(job)) for j, job in enumerate(b.jobs)]
                start, _, _ = waterfill.WaterFilling(share_spare_time=False).plan(b, pred)
                ls.repair(jobs, start, b)
                repaired = {job: [x.calls[a] for a in x.S] for job, x in zip(b.jobs, jobs)}
                self.assertLessEqual(info.value, self.plan_value(b, pred, repaired) + 1e-12)
                again, _, info2 = ls.LocalSearch(transfer=transfer).plan(b, pred)
                self.assertEqual(again, plan)
                self.assertEqual(info2.value, info.value)

    def test_candidates(self):
        self.assertEqual(ls.lengths(0).tolist(), [0])
        self.assertEqual(ls.lengths(10).tolist(), [0, 1, 2, 3, 5, 8, 10])
        rng = np.random.default_rng(8)
        b, pred = self.setup_batch(rng, 1, 1)
        x = ls.candidates(b, 0, pred.possible_profiles("j0"))
        self.assertTrue(all(x.t <= b.planning_ms + 1e-9))
        self.assertTrue(any(c.N == 0 for c in x.calls))


if __name__ == "__main__":
    unittest.main()
