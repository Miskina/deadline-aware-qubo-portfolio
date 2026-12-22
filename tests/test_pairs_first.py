"""Unit tests of the pairs-first baselines (design note 18) on constructed batches (no data)."""
import itertools
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fakes  # noqa: E402

from qubo_portfolio.scheduling import waterfill  # noqa: E402
from qubo_portfolio.scheduling.baselines import modos  # noqa: E402
from qubo_portfolio.scheduling.baselines.pairs_first import PairsFirst, full_quality, pairs_by_quality, pairs_by_time  # noqa: E402
from qubo_portfolio.scheduling.problem import Call, calls  # noqa: E402

RULES = (pairs_by_quality, pairs_by_time)


def batch_of(F, s, accepts, Bp, zero=0.9):
    """A batch without margins: F, s (jobs, configurations), accepts (configurations, devices)."""
    F, s, accepts = np.asarray(F, float), np.asarray(s, float), np.asarray(accepts, bool)
    b = fakes.batch(np.random.default_rng(0), jobs=len(F), devices=accepts.shape[1], configurations=accepts.shape[0], Bp=Bp, margins=False)
    b.accepts[:], b.F_hat[:], b.s_hat[:], b.zero_values[:] = accepts, F, s, zero
    return b


def prediction(b, curves):
    """curves[j][c]: the predicted values at N = 0, 1, ..."""
    return fakes.FakePrediction({(job, conf): fakes.FakeValue(curves[j][c]) for j, job in enumerate(b.jobs) for c, conf in enumerate(b.configurations)})


def problem(b, pred, idle=()):
    rm = waterfill.running_minima(b, pred, waterfill.all_pairs)
    flags = np.zeros(len(b.jobs), bool)
    for j in idle:
        waterfill.leave_without_call(rm, flags, j, float(b.zero_values[j]))
    return waterfill.one_call_problem(rm, flags)


def random_batch(rng, unfit=0.1):
    """1-3 jobs, 2 devices, 3 configurations (device 0 runs c0 and c2, device 1 runs c1), noisy decreasing values."""
    b = fakes.batch(rng, jobs=int(rng.integers(1, 4)), devices=2, configurations=3, Bp=float(rng.uniform(15, 60)))
    curves = {}
    for j, job in enumerate(b.jobs):
        for c, conf in enumerate(b.configurations):
            curves[job, conf] = fakes.FakeValue(fakes.decreasing(rng, int(rng.integers(2, 25))))
            if rng.random() < unfit:
                b.F_hat[j, c] = b.planning_ms * 1.1
    return b, fakes.FakePrediction(curves)


def loads_of(b, plan):
    load = np.zeros(len(b.devices))
    for j, job in enumerate(b.jobs):
        for c in calls(plan, job):
            load[c.device] += b.planned_ms(j, c)
    return load


def optimum_on(b, prob, fixed):
    """Brute force: every job one call on its fixed pair, loads within B'; the smallest largest regret against the references."""
    pairs, options = b.pairs(), []
    for j, p in enumerate(fixed):
        d, c = pairs[p]
        m = prob.running_min[j][p]
        options.append([(d, b.setup_ms(j, c) + b.iteration_ms(j, c) * N, v - prob.reference[j]) for N, v in enumerate(m)])
    best = np.inf
    for pick in itertools.product(*options):
        load = np.zeros(len(b.devices))
        for d, t, _ in pick:
            load[d] += t
        if (load <= b.planning_ms + 1e-9).all():
            best = min(best, max(r for _, _, r in pick))
    return best


class PairRules(unittest.TestCase):
    # c0 and c2 on device 0, c1 on device 1
    accepts = [[1, 0], [0, 1], [1, 0]]

    def test_best_pair_ignores_the_load(self):
        b = batch_of([[1, 1, 1]] * 2, [[1, 1, 1]] * 2, self.accepts, 20)
        low, high = [0.8, 0.5, 0.1], [0.8, 0.5, 0.3]
        pred = prediction(b, [[high, low, high]] * 2)
        self.assertEqual([b.pairs()[p] for p in pairs_by_quality(problem(b, pred), b)], [(1, 1), (1, 1)])

    def test_ties_go_to_the_shorter_time_then_the_first_pair(self):
        b = batch_of([[5, 5, 2], [3, 3, 3]], np.ones((2, 3)), self.accepts, 20)
        pred = prediction(b, [[[0.8, 0.2]] * 3] * 2)
        pairs = b.pairs()                                            # (0, c0), (0, c2), (1, c1)
        self.assertEqual([pairs[p] for p in pairs_by_quality(problem(b, pred), b)], [(0, 2), (0, 0)])

    def test_time_is_that_of_the_first_count_reaching_the_best_value(self):
        b = batch_of([[1, 1, 30]], [[1, 1, 1]], self.accepts, 20)
        pred = prediction(b, [[[0.8, 0.2, 0.4, 0.2], [0.8, 0.7, 0.3], [0.8, 0.1]]])
        value, time = full_quality(problem(b, pred), b)
        self.assertEqual(value.tolist(), [[0.2, np.inf, 0.3]])       # c2's set-up exceeds B'
        self.assertEqual(time.tolist(), [[2.0, np.inf, 3.0]])

    def test_shortest_job_first_to_the_device_that_finishes_it_first(self):
        # full-quality times (device 0, device 1): j0 (6, 7), j1 (2, 9), j2 (3, 6); the order is j1, j2, j0
        b = batch_of([[6, 7, 99], [2, 9, 99], [3, 6, 99]], np.ones((3, 3)), self.accepts, 20)
        pred = prediction(b, [[[0.5]] * 3] * 3)
        # j1 -> device 0 (load 2, 0); j2: 5 against 6 -> device 0 (5, 0); j0: 11 against 7 -> device 1 (in batch order: device 0)
        self.assertEqual([b.pairs()[p][0] for p in pairs_by_time(problem(b, pred), b)], [1, 0, 0])

    def test_time_rule_takes_the_best_configuration_of_the_device(self):
        b = batch_of([[1, 50, 9]], np.ones((1, 3)), self.accepts, 20)
        pred = prediction(b, [[[0.5], [0.1], [0.4]]])
        self.assertEqual([b.pairs()[p] for p in pairs_by_time(problem(b, pred), b)], [(0, 2)])   # better, though longer than c0

    def test_an_idle_job_takes_no_time(self):
        b = batch_of([[1, 1, 1]] * 2, np.ones((2, 3)), self.accepts, 20)
        pred = prediction(b, [[[0.8, 0.3]] * 3] * 2)
        value, time = full_quality(problem(b, pred, idle=[1]), b)
        self.assertEqual((value[1].tolist(), time[1].tolist()), ([0.9] * 3, [0.0] * 3))


class RestrictedWaterFilling(unittest.TestCase):
    def test_equals_the_optimum_over_the_fixed_pairs(self):
        rng, checked = np.random.default_rng(1), 0
        for _ in range(300):
            b, pred = random_batch(rng)
            for rule in RULES:
                prob = problem(b, pred)
                fixed = rule(prob, b)
                best = optimum_on(b, prob, fixed)
                level = waterfill.level_search(b, pred, pairs=rule)
                if not np.isfinite(best):                            # the pairs do not fit together: a job goes idle
                    self.assertTrue(level.idle)
                    continue
                self.assertAlmostEqual(level.value, best, delta=1e-11)
                lowered = waterfill.lower_each_device(level.plan, level, b, pred)
                worst = max(waterfill.job_regret(level, b, pred, j, calls(lowered, job)) for j, job in enumerate(b.jobs))
                self.assertAlmostEqual(worst, best, delta=1e-11)
                self.assertTrue((loads_of(b, lowered) <= b.planning_ms + 1e-9).all())
                self.assertGreaterEqual(level.value, waterfill.level_search(b, pred).value - 1e-11)   # Corollary cor:assign-first
                checked += 1
        self.assertGreater(checked, 300)

    def test_the_references_stay_over_every_pair(self):
        rng = np.random.default_rng(2)
        for _ in range(50):
            b, pred = random_batch(rng, unfit=0.0)
            level = waterfill.level_search(b, pred, pairs=pairs_by_time)
            if not level.idle:
                np.testing.assert_array_equal(level.problem.reference, problem(b, pred).reference)

    def test_sharing_stays_on_the_fixed_pairs(self):
        rng, switched, moved = np.random.default_rng(3), 0, 0
        for _ in range(200):
            b, pred = random_batch(rng)
            for rule in RULES:
                level = waterfill.level_search(b, pred, pairs=rule)
                assert level.problem.pair is not None
                pairs = b.pairs()
                for share in (waterfill.share_as_run, waterfill.share_with_margins, waterfill.share_as_written):
                    plan = PairsFirst(rule, refine=(waterfill.lower_each_device, share)).plan(b, pred).plan
                    for j, job in enumerate(b.jobs):
                        if job not in level.idle:
                            (call,) = calls(plan, job)
                            d, c = pairs[level.problem.pair[j]]
                            self.assertEqual((call.device, call.configuration), (d, b.configurations[c]))
                    if share is waterfill.share_with_margins and not level.idle:
                        self.assertTrue((loads_of(b, plan) <= b.planning_ms + 1e-6).all())
                moved += PairsFirst(rule).plan(b, pred).plan != level.plan
                free = waterfill.WaterFilling().plan(b, pred).plan
                switched += free != PairsFirst(rule).plan(b, pred).plan
        self.assertGreater(moved, 50)
        self.assertGreater(switched, 50)

    def test_sharing_would_switch_without_the_restriction(self):
        # one job: c0 is best within B', but with a set-up margin c2 (better, not fitting with margins) fits at the point estimates
        b = batch_of([[1, 99, 10]], np.ones((1, 3)), [[1, 0], [0, 1], [1, 0]], 12)
        b.margins[2, 0] = 1.3
        pred = prediction(b, [[[0.8, 0.5, 0.4], [0.9], [0.2, 0.1]]])
        self.assertEqual(calls(waterfill.WaterFilling().plan(b, pred).plan, "j0")[0].configuration, "c2")
        self.assertEqual(calls(PairsFirst().plan(b, pred).plan, "j0"), (Call(0, "c0", 2),))

    def test_pairs_are_chosen_again_when_a_job_goes_idle(self):
        # both best on device 0, where their set-ups (8 + 7) exceed 10: j0, the longer smallest set-up, goes idle; the rule is asked twice
        b = batch_of([[8, 99, 99], [7, 99, 99]], np.ones((2, 3)), [[1, 0], [0, 1], [1, 0]], 10)
        pred = prediction(b, [[[0.8, 0.5], [0.9], [0.9]]] * 2)
        rounds = []

        def rule(prob, batch):
            rounds.append(prob.idle.tolist())
            return pairs_by_quality(prob, batch)
        level = waterfill.level_search(b, pred, pairs=rule)
        self.assertEqual(rounds, [[False, False], [True, False]])
        self.assertEqual((level.idle, calls(level.plan, "j0")), (frozenset({"j0"}), ()))
        self.assertEqual(calls(level.plan, "j1")[0].device, 0)


class Modos(unittest.TestCase):
    def test_the_same_share_for_every_job(self):
        """One device, two jobs that improve by 0.1 per iteration from 0.9 to 0.1 and from 0.5 to 0.1: with time for 6 iterations
        together, the largest common share is 1/2 (4 of 8 and 2 of 4)."""
        b = batch_of([[1], [1]], [[1], [1]], [[1]], 8)
        long, short = np.linspace(0.9, 0.1, 9), np.linspace(0.5, 0.1, 5)
        pred = prediction(b, [[long], [short]])
        # alone within B' = 8: 7 iterations reach 0.2 for j0, 4 reach 0.1 for j1
        level = modos.share_level(b, pred)
        N = [calls(level.plan, job)[0].N for job in b.jobs]
        top = np.array([0.2, 0.1])
        reached = [(0.9 - long[N[0]]) / (0.9 - top[0]), (0.5 - short[N[1]]) / (0.5 - top[1])]
        self.assertEqual(N, [4, 2])                                  # 4/7 and 2/4: share 1/2; a share above it needs 3 of j1
        self.assertAlmostEqual(min(reached), 0.5)

    def test_the_share_is_the_largest_that_fits(self):
        rng, below = np.random.default_rng(4), 0
        for _ in range(300):
            b, pred = random_batch(rng)
            level = modos.share_level(b, pred)
            prob = level.problem
            assert prob.pair is not None
            self.assertTrue((loads_of(b, level.plan) <= b.planning_ms + 1e-9).all())
            if level.idle:
                continue
            every = problem(b, pred)
            self.assertEqual(list(prob.pair), pairs_by_time(every, b))
            value, _ = full_quality(every, b)
            top = np.array([value[j, p] for j, p in enumerate(prob.pair)])
            N = np.array([calls(level.plan, job)[0].N for job in b.jobs])
            fits = [phi for phi in np.linspace(0, 1, 201) if modos.counts_at_share(prob, b, top, phi) is not None]
            best = modos.counts_at_share(prob, b, top, max(fits))
            assert best is not None
            self.assertTrue((N >= best).all())
            below += max(fits) < 1
        self.assertGreater(below, 30)

    def test_the_planner_keeps_the_pairs(self):
        rng = np.random.default_rng(5)
        for _ in range(100):
            b, pred = random_batch(rng)
            level, planned = modos.share_level(b, pred), modos.Modos().plan(b, pred)
            assert level.problem.pair is not None
            for j, job in enumerate(b.jobs):
                if job not in level.idle:
                    (call,) = calls(planned.plan, job)
                    d, c = b.pairs()[level.problem.pair[j]]
                    self.assertEqual((call.device, call.configuration), (d, b.configurations[c]))

    def test_jobs_that_do_not_fit_together(self):
        b = batch_of([[8], [7]], [[1], [1]], [[1]], 10)
        level = modos.share_level(b, prediction(b, [[[0.8, 0.5]]] * 2))
        self.assertEqual(level.idle, frozenset({"j0"}))
        self.assertEqual(calls(level.plan, "j1"), (Call(0, "c0", 1),))


if __name__ == "__main__":
    unittest.main()
