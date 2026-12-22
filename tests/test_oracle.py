"""The oracle over every N against brute force on constructed batches."""
import itertools
import unittest
from unittest import mock

import numpy as np

from qubo_portfolio.data.profiles import Profile, at
from qubo_portfolio.evaluation import oracle
from qubo_portfolio.evaluation.oracle import Job, Pair
from qubo_portfolio.scheduling.problem import RANK


def make_pair(rng, device, B, floor, top=6):
    """A noisy profile (it need not fall with N) with counts 1, 2, 4, 6."""
    grid = np.array([0, 1, 2, 4, top])
    centre = floor + rng.uniform(.05, .3) * np.exp(-rng.uniform(.3, 1.5) * np.arange(4)) + .02 * rng.random(4)
    runs = np.vstack([np.sort(rng.uniform(.3, .7, RANK)), np.sort(centre[:, None] * rng.uniform(.6, 1.6, (4, RANK)), axis=1)])
    return Pair(Profile(grid, runs), device, f"c{device}", B * rng.uniform(.15, .4), B * rng.uniform(.04, .15))


def make_jobs(rng, jobs, devices, B=10.0):
    out = []
    for _ in range(jobs):
        floor = rng.uniform(0, .05)
        pairs = tuple(make_pair(rng, d, B, floor) for d in range(devices))
        out.append(Job(pairs, float(rng.uniform(.3, .8)), min(float(p.profile.runs.min()) for p in pairs), float(rng.uniform(.6, 1))))
    return out


def multisets(job, B, devices):
    """Every multiset of the job's calls that fits B on its own: [(load per device, loss)]."""
    calls = [(p, N) for p in job.pairs for N in range(int((B - p.setup_ms) / p.iteration_ms) + 1)]
    out = [(np.zeros(devices), job.loss(job.zero_value))]

    def extend(start, load, draws):
        for i in range(start, len(calls)):
            p, N = calls[i]
            new = load.copy()
            new[p.device] += p.time_ms(N)
            if new[p.device] <= B:
                pool = np.sort(np.concatenate([draws, at(p.profile, N)]))
                out.append((new, job.loss(float(pool[RANK - 1]))))
                extend(i, new, pool)
    extend(0, np.zeros(devices), np.empty(0))
    return out


def brute_force(jobs, B, devices):
    best = np.inf
    for pick in itertools.product(*[multisets(job, B, devices) for job in jobs]):
        if np.sum([load for load, _ in pick], axis=0).max() <= B:
            best = min(best, max(v for _, v in pick))
    return best


class Oracle(unittest.TestCase):
    B = 10.0

    def test_equals_brute_force(self):
        rng = np.random.default_rng(1)
        several = 0
        for jobs, devices, times in ((1, 1, 25), (1, 2, 8), (2, 1, 15)):
            for _ in range(times):
                batch = make_jobs(rng, jobs, devices)
                got = oracle.solve(batch, self.B, devices)
                want = max(brute_force(batch, self.B, devices), 0.0)
                self.assertFalse(got.stopped)
                self.assertAlmostEqual(max(got.loss, 0.0), want, delta=2 * oracle.TOL)
                several += sum(c.copies for c in got.plan) > jobs
        self.assertGreater(several, 5)        # plans with several calls per job occur

    def test_plan_fits_and_bound_holds(self):
        rng = np.random.default_rng(2)
        for _ in range(40):
            batch = make_jobs(rng, 3, 2)
            got = oracle.solve(batch, self.B, 2)
            load = np.zeros(2)
            for c in got.plan:
                load[c.pair.device] += c.copies * c.pair.time_ms(c.N)
            self.assertLessEqual(load.max(), self.B * (1 + oracle.LOAD_TOL))
            self.assertLessEqual(got.bound, got.loss + oracle.TOL)
            self.assertLessEqual(got.loss - got.bound, oracle.TOL)
            self.assertAlmostEqual(max(oracle.job_losses(batch, got.plan)), got.loss, delta=1e-7)

    def test_shortest_is_the_first_count(self):
        rng = np.random.default_rng(3)
        for _ in range(100):
            p = make_pair(rng, 0, self.B, .02, top=60)
            level = float(rng.choice(p.profile.runs.ravel())) + rng.uniform(-1e-3, 1e-3)
            longest = int(rng.integers(0, 80))
            want = {}
            for N in range(longest + 1):
                c = int((at(p.profile, N) <= level).sum())
                if c > max(want.values(), default=0):
                    want[N] = c
            self.assertEqual(oracle.shortest(p.profile, level, longest), want)

    def test_no_pairs_keeps_the_zero_value(self):
        batch = [Job((), .5, .1, .9), Job((), .3, .1, .9)]
        got = oracle.solve(batch, self.B, 1)
        self.assertEqual(got.plan, ())
        self.assertAlmostEqual(got.loss, 50.0, delta=oracle.TOL)

    def test_time_limit_is_reported(self):
        batch = make_jobs(np.random.default_rng(4), 2, 1)
        self.assertTrue(oracle.solve(batch, self.B, 1, limit_s=0.0).stopped)
        with mock.patch.object(oracle, "milp", return_value=mock.Mock(status=1, x=None)):
            got = oracle.solve(batch, self.B, 1)
        self.assertEqual((got.stopped, got.programs, got.plan), (True, 0, ()))

    def test_below_bound(self):
        np.testing.assert_array_equal(oracle.below_bound(np.array([1.0, 1.0 - 5e-7, .9]), np.ones(3)), [False, False, True])


if __name__ == "__main__":
    unittest.main()
