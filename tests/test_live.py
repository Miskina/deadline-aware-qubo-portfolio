"""Reading a live run: which calls give draws, what a job reports, lateness."""
import unittest

import numpy as np
import pandas as pd

from qubo_portfolio.evaluation import live
from qubo_portfolio.scheduling.problem import Batch


def sent():
    one = np.ones((2, 1))
    batch = Batch(("a", "b"), ("cpu",), ("X",), np.ones((1, 1), bool), one, one, np.ones((1, 2)), np.ones(1, int), np.array([.5, .6]), 500., 450.)
    return live.Sent("k", "cpu", 50., batch, {})


class Live(unittest.TestCase):
    def test_which_calls_are_read(self):
        self.assertTrue(live.was_read(10, 10, 499., 500.))
        self.assertTrue(live.was_read(10, 4, 510., 500.))     # stopped at the deadline: keeps what it completed
        self.assertFalse(live.was_read(10, 0, 510., 500.))    # still in its set-up at the deadline
        self.assertTrue(live.was_read(0, 0, 499., 500.))      # set-up only, in time: its start states
        self.assertFalse(live.was_read(-1, -1, 499., 500.))   # not launched

    def test_a_job_pools_its_calls_and_falls_back(self):
        def call(job, lowest, read=True):
            return dict(batch="k", job=job, read=read, lowest=np.asarray(lowest, float))
        six = np.arange(6) / 100
        got = live.live_values([call("a", six), call("a", six), call("b", [.1] * 20, read=False)], [sent()], {"a": .5, "b": .6})
        self.assertEqual(got, {("k", "a"): .05, ("k", "b"): .6})
        few = [0.] * 5 + [np.inf] * 10                        # fewer than 11 runs finished
        self.assertEqual(live.live_values([call("a", few)], [sent()], {"a": .5, "b": .6})[("k", "a")], .5)

    def test_lateness_weighs_layouts_the_same(self):
        t = pd.DataFrame({"budget_ms": 500., "layout": ["x", "x", "x", "x", "y"], "late_ms": [0., 0., 0., 5., 1.]})
        L = live.lateness(t).loc[500.]
        self.assertEqual((L.share, L.longest), (62.5, 1.))


if __name__ == "__main__":
    unittest.main()
