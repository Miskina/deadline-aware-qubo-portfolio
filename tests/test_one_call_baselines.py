"""The one-call baselines (design note 16) on constructed inputs: each rule against the run's rule written out independently,
the own-length cap, the point values at B' against q-hat, the single best solver's pick, and the greedy start's cut-back."""
import hashlib
import itertools
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fakes  # noqa: E402

from qubo_portfolio.data.profiles import Profile  # noqa: E402
from qubo_portfolio.execution import simulate  # noqa: E402
from qubo_portfolio.fitting import single_best  # noqa: E402
from qubo_portfolio.prediction.performance import ProfilePrediction, TrainingProfiles, WeightedMeanValue  # noqa: E402
from qubo_portfolio.prediction.point import RunPointValues  # noqa: E402
from qubo_portfolio.scheduling import baselines as bl  # noqa: E402
from qubo_portfolio.scheduling.problem import RANK, Batch, Call, calls, plan_of  # noqa: E402
from qubo_portfolio.scheduling.sequencing import LaunchOrder  # noqa: E402
from qubo_portfolio.scheduling.shared import longest_call  # noqa: E402


def typed_batch(rng, types, configurations, Bp=200.0):
    """A batch with one job per device; configuration c runs on every device of type configurations[c][1]."""
    names = tuple(f"x{k:02d}" for k in rng.permutation(40)[:len(types)])
    acc = np.array([[t == ct for t in types] for _, ct in configurations], bool)
    J, C = len(types), len(configurations)
    return Batch(names, tuple(types), tuple(c for c, _ in configurations), acc, rng.uniform(1, 20, (J, C)),
                 rng.uniform(0.5, 3, (J, C)), rng.uniform(1.0, 1.3, (C, 2)), np.ones(C, np.int64), rng.uniform(0.4, 0.6, J),
                 Bp + 15.0, Bp)


CONFS = [("A/cpu", "cpu"), ("B/cpu", "cpu"), ("B/gpu", "gpu"), ("C/fpga", "fpga")]


def hash_order(names):
    return sorted(range(len(names)), key=lambda p: (hashlib.sha256(f"0:{names[p]}".encode()).digest(), names[p]))


def greedy_written_out(scores, names, types):
    """The run's greedy as its docstring states it, written independently."""
    J, C, D = scores.shape
    left, free, out = hash_order(names), set(range(D)), {}
    while left:
        def priority(p):
            best = sorted(min(scores[p, c, d] for c in range(C) for d in free if types[d] == t) for t in {types[d] for d in free})
            best = [v for v in best if np.isfinite(v)]
            return None if not best else best[1] - best[0] if len(best) > 1 else np.inf
        given = [priority(p) for p in left]
        pr = [x for x in given if x is not None]
        if len(pr) < len(given):
            return None
        p = left[pr.index(max(pr))]
        c, d = min(((c, d) for c in range(C) for d in sorted(free)), key=lambda x: (scores[p, x[0], x[1]], x[0], x[1]))
        out[p] = (c, d)
        free.remove(d)
        left.remove(p)
    return [out[p] for p in range(J)]


class Orders(unittest.TestCase):
    def test_instance_order(self):
        names = ["b", "a", "c", "d"]
        self.assertEqual(bl.instance_order(names), hash_order(names))
        perm = [2, 0, 3, 1]
        order = [names[p] for p in bl.instance_order(names)]
        self.assertEqual([[names[q] for q in perm][p] for p in bl.instance_order([names[q] for q in perm])], order)
        self.assertGreater(len({tuple(bl.instance_order(names, s)) for s in range(5)}), 1)   # the seed matters
        with self.assertRaises(ValueError):
            bl.instance_order(["a", "a"])

    def test_size_order_and_ranks(self):
        self.assertEqual(bl.size_order(["a", "b", "c", "d"], {"a": 5, "b": 9, "c": 5, "d": 1}), [1, 0, 2, 3])
        np.testing.assert_array_equal(bl.rank_costs(np.array([[0.3, 0.1, 0.3, 0.2]])), [[2, 0, 3, 1]])


class Greedy(unittest.TestCase):
    def test_against_the_rule_written_out(self):
        rng = np.random.default_rng(1)
        for _ in range(300):
            types = list(rng.choice(["cpu", "gpu", "fpga"], size=int(rng.integers(2, 5))))
            b = typed_batch(rng, types, CONFS)
            v = np.round(rng.uniform(0, 1, (len(types), len(CONFS))), 1)   # coarse: many ties
            scores = bl.masked(b, v)
            self.assertEqual(bl.hardware_aware_greedy(scores, b.jobs, b.devices), greedy_written_out(scores, b.jobs, b.devices))

    def test_largest_regret_first(self):
        types = ["cpu", "gpu"]
        b = Batch(("p", "q"), tuple(types), ("A/cpu", "B/gpu"), np.array([[True, False], [False, True]]), np.ones((2, 2)),
                  np.ones((2, 2)), np.ones((2, 2)), np.ones(2, np.int64), np.zeros(2), 110.0, 100.0)
        v = np.array([[0.1, 0.2], [0.1, 0.9]])   # q loses 0.8 off the cpu, p only 0.1: q gets the cpu
        assign = bl.hardware_aware_greedy(bl.masked(b, v), b.jobs, b.devices)
        self.assertEqual(assign, [(1, 1), (0, 0)])

    def test_dead_end(self):
        b = Batch(("p", "q"), ("cpu", "cpu"), ("A/cpu",), np.array([[True, False]]), np.ones((2, 1)), np.ones((2, 1)),
                  np.ones((1, 2)), np.ones(1, np.int64), np.zeros(2), 110.0, 100.0)
        self.assertIsNone(bl.hardware_aware_greedy(bl.masked(b, np.zeros((2, 1))), b.jobs, b.devices))


class JobByJobRules(unittest.TestCase):
    def test_against_the_rule_written_out(self):
        rng = np.random.default_rng(2)
        for _ in range(300):
            types = list(rng.choice(["cpu", "gpu", "fpga"], size=int(rng.integers(2, 5))))
            b = typed_batch(rng, types, CONFS)
            order = list(rng.permutation(len(types)))
            scores = bl.masked(b, bl.rank_costs(np.round(rng.uniform(0, 1, (len(types), len(CONFS))), 1)))
            got = bl.independent_first_available(scores, order)
            free, want = set(range(len(types))), {}
            for p in order:
                opts = [(scores[p, c, d], c, d) for c in range(len(CONFS)) for d in sorted(free) if np.isfinite(scores[p, c, d])]
                if not opts:
                    want = None
                    break
                _, c, d = min(opts)
                want[p] = (c, d)
                free.remove(d)
            self.assertEqual(got, None if want is None else [want[p] for p in range(len(types))])


class Steps(unittest.TestCase):
    def test_planned_n_and_the_own_cap(self):
        rng = np.random.default_rng(3)
        b = fakes.batch(rng, jobs=2, devices=2, configurations=2, Bp=300.0)
        for j, c in itertools.product(range(2), range(2)):
            n = bl.planned_n(b, j, c, 300.0)
            self.assertEqual(n, longest_call(300.0, b.setup_ms(j, c), b.iteration_ms(j, c)))
            self.assertLessEqual(b.setup_ms(j, c) + b.iteration_ms(j, c) * n, 300.0 + 1e-9)
            self.assertEqual(bl.planned_n(b, j, c, 300.0, own_end=5), min(n, 5))

    def test_queue_round_robin(self):
        names = ("a", "b", "c", "d", "e")
        q = bl.algo_queue(names, ("cpu", "gpu", "fpga"), {"cpu": "X/cpu", "fpga": "X/fpga"})
        order = bl.instance_order(names)
        for r, p in enumerate(order):
            self.assertEqual(q[p][0], (0, 2)[r % 2])
        self.assertEqual(sorted(x[2] for x in q), [2, 2, 3, 3, 3])
        rng = np.random.default_rng(4)
        b = typed_batch(rng, ["cpu", "gpu"], [("X/cpu", "cpu"), ("X/gpu", "gpu")])
        b = Batch(names[:3], b.devices, b.configurations, b.accepts, rng.uniform(1, 5, (3, 2)), rng.uniform(0.1, 1, (3, 2)),
                  b.margins, b.granularity, np.zeros(3), b.deadline_ms, b.planning_ms)
        ends = {("a", "X/cpu"): 7, ("b", "X/cpu"): 7, ("c", "X/cpu"): 7}
        info = bl.AlgorithmQueue("X", {"cpu": "X/cpu"}, lambda j, c: ends[(j, c)]).plan(b, fakes.FakePrediction())
        for j, job in enumerate(b.jobs):
            (call,) = calls(info.plan, job)
            self.assertEqual((call.device, call.configuration), (0, "X/cpu"))
            self.assertEqual(call.N, min(7, bl.planned_n(b, j, 0, b.planning_ms / 3)))
        open_ = bl.AlgorithmQueue("X", {"cpu": "X/cpu"}, own_length_cap=False).plan(b, fakes.FakePrediction())
        self.assertEqual([calls(open_.plan, x)[0].N for x in b.jobs], [bl.planned_n(b, j, 0, b.planning_ms / 3) for j in range(3)])
        with self.assertRaises(ValueError):
            bl.AlgorithmQueue("X", {"cpu": "X/cpu"}).plan(b, fakes.FakePrediction())

    def test_fallback_point_values_are_q_hat(self):
        rng = np.random.default_rng(5)
        b = fakes.batch(rng, jobs=2, devices=2, configurations=3, Bp=60.0)
        vals = {(job, c): fakes.FakeValue(fakes.decreasing(rng, 30)) for job in b.jobs for c in b.configurations}
        V = bl.point_values(b, fakes.FakePrediction(vals))
        for j, job in enumerate(b.jobs):
            for c, conf in enumerate(b.configurations):
                n = min(bl.planned_n(b, j, c, b.planning_ms), 29)
                self.assertEqual(V[j, c], vals[(job, conf)].v[n])

    def test_one_call_execution_is_a_device_queue(self):
        """LaunchOrder + simulate.run on a one-call plan = each device runs its calls by (planned time, job) from D-hat, as
        `pipeline.queue_steps` does with unit multipliers."""
        rng = np.random.default_rng(6)
        for _ in range(200):
            b = fakes.batch(rng, jobs=4, devices=2, configurations=2, Bp=float(rng.uniform(20, 80)))
            plan = plan_of({job: [Call(int(c) % 2, b.configurations[int(c)], int(rng.integers(0, 25)))]
                            for job, c in zip(b.jobs, rng.integers(0, 2, 4))})
            measured = simulate.Measured(b.F_hat * rng.uniform(0.8, 1.3, b.F_hat.shape), b.s_hat * rng.uniform(0.8, 1.3, b.s_hat.shape))
            got = {e.job: (e.N_launched, e.N_read) for e in simulate.run(LaunchOrder().schedule(plan, b), b, measured)}
            for d in range(2):
                mine = sorted((b.planned_ms(j, calls(plan, x)[0]), j) for j, x in enumerate(b.jobs) if calls(plan, x)[0].device == d)
                clock = b.decision_ms
                for _, j in mine:
                    call = calls(plan, b.jobs[j])[0]
                    c = b.index[call.configuration]
                    left = b.deadline_ms - clock
                    if b.planned_ms(j, call) <= left + 1e-9:
                        N = call.N
                    elif b.setup_ms(j, c) <= left + 1e-9:
                        N = min(call.N, int(np.floor(max(left - b.setup_ms(j, c), 0) / b.iteration_ms(j, c))))
                    else:
                        N = -1
                    read = -1
                    if N >= 0:
                        F, s = measured.F[j, c], measured.s[j, c]
                        end = clock + F + s * N
                        read = N if end <= b.deadline_ms + 1e-9 else (
                            int(np.floor((b.deadline_ms - clock - F) / s)) if b.deadline_ms - clock >= F - 1e-9 else -1)
                        read = min(read, N)
                        clock = end
                    self.assertEqual(got[b.jobs[j]], (N, read))


def training_and_prediction(rng):
    """Four training profiles of one set, three query jobs with weights over them."""
    energy = []
    for _ in range(4):
        grid = np.r_[0, 1, np.unique(rng.integers(2, 400, 6))]
        runs = np.sort(-np.cumsum(rng.exponential(1.0, (len(grid), 20)), axis=0) - 50, axis=1)
        energy.append(Profile(grid, np.sort(runs, axis=1)[:, :RANK]))
    tp = TrainingProfiles(["t0", "t1", "t2", "t3"], {"s": energy}, [(-200.0, 300.0)] * 4)
    W = np.array([[0.5, 0.0, 0.25, 0.25], [0.0, 0.0, 1.0, 0.0], [0.1, 0.2, 0.3, 0.4]])
    return tp, ProfilePrediction(tp, ["j0", "j1", "j2"], W, W, {"S/cpu": "s", "S/gpu": "s"})


class PointValues(unittest.TestCase):
    def test_sequential_sum_and_q_hat(self):
        rng = np.random.default_rng(7)
        tp, pred = training_and_prediction(rng)
        P = RunPointValues(pred)
        b = Batch(("j0", "j1", "j2"), ("cpu", "gpu", "cpu"), ("S/cpu", "S/gpu"), np.array([[1, 0, 1], [0, 1, 0]], bool),
                  rng.uniform(1, 5, (3, 2)), rng.uniform(0.05, 0.5, (3, 2)), np.ones((2, 2)) * 1.1, np.ones(2, np.int64), np.zeros(3),
                  130.0, 120.0)
        V = P.point_values(b)
        for j, job in enumerate(b.jobs):
            w = pred.W_values[j]
            q = WeightedMeanValue(*tp.slopes("s").average(w[w != 0], np.flatnonzero(w)))
            for c in range(2):
                N = bl.planned_n(b, j, c, b.planning_ms)
                want = 0.0
                for x in range(4):
                    want = want + w[x] * float(tp.value("s", x, np.array([N]))[0])
                self.assertEqual(V[j, c], want)
                self.assertAlmostEqual(V[j, c], float(q.values(N)[-1]), delta=1e-9)
        np.testing.assert_allclose(bl.point_values(b, pred), V, rtol=0, atol=1e-9)

    def test_same_value_in_any_batch(self):
        rng = np.random.default_rng(8)
        _, pred = training_and_prediction(rng)
        one, many = RunPointValues(pred), RunPointValues(pred)
        many.prepare([(j, "S/cpu", N) for j in ("j0", "j1", "j2") for N in (0, 1, 17, 399, 5000)])
        for j in ("j0", "j1", "j2"):
            for N in (0, 1, 17, 399, 5000):
                one.prepare([(j, "S/gpu", N)])
                self.assertEqual(one.at(j, "S/gpu", N), many.at(j, "S/cpu", N))


class SingleBest(unittest.TestCase):
    def test_pick(self):
        losses = {("L", 0.5, "SA"): [0.2, 0.0], ("L", 0.5, "bSB"): [0.05, 0.05], ("L", 0.5, "tabu"): [0.05, 0.05],
                  ("L", 1.0, "SA"): [0.1, 0.0], ("L", 1.0, "dSB"): [0.06, 0.0]}
        pick = single_best.pick_single_best(losses)
        self.assertEqual(pick[("L", 0.5)], "bSB")      # tie with tabu: queue+bSB sorts first
        self.assertEqual(pick[("L", 1.0)], "dSB")
        self.assertEqual(single_best.method_order(["tabu", "dSB", "SA", "bSB"]), ["SA", "bSB", "dSB", "tabu"])


class GreedyStartRules(unittest.TestCase):
    def test_least_knot(self):
        q = WeightedMeanValue([0, 1, 4, 10, 30, 60], [0.9, 0.5, 0.3, 0.3, 0.3, 0.2])
        self.assertEqual(q.best(12), (0.3, 12))
        self.assertEqual(bl.least_knot(q, 12), 4)      # the first knot reaching 0.3, not the largest N
        self.assertEqual(bl.least_knot(q, 3), 3)       # best within 3 lies between knots: N itself
        self.assertEqual(bl.least_knot(q, 100), 60)
        with self.assertRaises(TypeError):
            bl.least_knot(fakes.FakeValue([0.5, 0.4]), 1)

    def test_start_plans_greedy_at_its_own_budget(self):
        rng = np.random.default_rng(9)
        types = ["cpu", "gpu"]
        b = typed_batch(rng, types, [("A/cpu", "cpu"), ("B/gpu", "gpu")], Bp=100.0)
        vals = {(job, c): WeightedMeanValue([0, 1, 5, 20, 60, 200], np.sort(rng.uniform(0.1, 0.9, 6))[::-1])
                for job in b.jobs for c in b.configurations}
        pred = fakes.FakePrediction(vals)
        ends = lambda j, c: 1000  # noqa: E731
        start = bl.GreedyStart(bl.HardwareAwareGreedy(ends), planning_ms=60.0).plan(b, pred)
        from dataclasses import replace
        g = bl.HardwareAwareGreedy(ends).plan(replace(b, planning_ms=60.0), pred)
        for job in b.jobs:
            (x,), (y,) = calls(g.plan, job), calls(start.plan, job)
            self.assertEqual((x.device, x.configuration), (y.device, y.configuration))
            self.assertEqual(y.N, bl.least_knot(vals[(job, x.configuration)], x.N))
            self.assertLessEqual(y.N, x.N)


if __name__ == "__main__":
    unittest.main()
