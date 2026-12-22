"""Job value -> reported loss -> batch loss and the worst job, on hand-calculated cases."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_evaluation_tables import job_rows  # noqa: E402

from qubo_portfolio import gap  # noqa: E402
from qubo_portfolio.evaluation import loss  # noqa: E402
from qubo_portfolio.evaluation.results.tables import TableError  # noqa: E402


class JobLoss(unittest.TestCase):
    def test_equals_gap_loss(self):
        rng = np.random.default_rng(1)
        v, b = rng.uniform(.2, .5, 50), rng.uniform(.1, .2, 50)
        r = b + rng.uniform(.01, .3, 50)
        got = loss.job_loss(v, b, r)
        self.assertTrue(all(got[i] == gap.loss(v[i], float(b[i]), float(r[i])) for i in range(50)))

    def test_hand_values(self):
        np.testing.assert_array_equal(loss.job_loss([0.25, 0.2, 0.15], [0.2] * 3, [0.3] * 3), 100 * (np.array([0.25, 0.2, 0.15]) - 0.2) / (0.3 - 0.2))
        self.assertLess(loss.job_loss([0.2 - 1e-12], [0.2], [0.3])[0], 0)

    def test_zero_denominator_refused(self):
        with self.assertRaises(TableError):
            loss.job_loss([0.3], [0.2], [0.2])
        with self.assertRaises(TableError):
            loss.job_loss([0.3], [0.2], [0.1])

    def test_no_draw_job(self):
        L_Q, C_Q = -10.0, 20.0
        v0 = float(gap.gap(np.array([0.0]), L_Q, C_Q)[0])
        best, rand = float(gap.gap(np.array([-9.0]), L_Q, C_Q)[0]), float(gap.gap(np.array([-4.0]), L_Q, C_Q)[0])
        self.assertAlmostEqual(loss.job_loss([v0], [best], [rand])[0], 180.0, places=10)


class Batch(unittest.TestCase):
    def test_batch_loss_and_worst_job(self):
        self.assertEqual(loss.batch_loss([-0.01, -0.002]), -0.002)
        self.assertEqual(loss.worst_position([-0.01, -0.002]), 0)
        self.assertEqual(loss.worst_position([0.3, 0.7, 0.7]), 1)
        self.assertTrue(np.isnan(loss.batch_loss([0.1, np.nan])))
        with self.assertRaises(TableError):
            loss.batch_loss([])

    def test_ties_by_position_not_name(self):
        j = job_rows([("cpu_gpu", 500, 0, [("zeta", "fz", 0.4), ("alpha", "fa", 0.4)])])
        r = loss.batch_rows(j)
        self.assertEqual((int(r.worst_position[0]), r.worst_instance[0], r.worst_family[0]), (0, "zeta", "fz"))

    def test_losses_at_or_below_zero_tie(self):
        j = job_rows([("cpu_gpu", 500, 0, [("a", "fa", -0.003), ("b", "fb", -0.001)])])
        r = loss.batch_rows(j)
        self.assertEqual(r.loss[0], -0.001)
        self.assertEqual(r.worst_instance[0], "a")

    def test_source_order_rule(self):
        j = job_rows([("cpu_gpu", 500, 0, [("a", "fa", 0.4), ("b", "fb", 0.4)])])
        j["source_order"] = [1, 0]
        self.assertEqual(loss.batch_rows(j, "position").worst_instance[0], "a")
        self.assertEqual(loss.batch_rows(j, "source_order").worst_instance[0], "b")
        self.assertEqual(loss.batch_rows(j, "source_order").jobs[0], "a|b")

    def test_unequal_batches(self):
        j = job_rows([("cpu_gpu", 500, 0, [("a", "f", 0.2), ("b", "g", 0.9)]),
                      ("cpu_gpu_strix", 500, 0, [("a", "f", 1.2), ("b", "g", 0.9), ("c", "h", 0.1)])])
        r = loss.batch_rows(j).set_index("layout")
        self.assertEqual(r.loc["cpu_gpu", "loss"], 0.9)
        self.assertEqual(r.loc["cpu_gpu_strix", "loss"], 1.2)
        self.assertEqual(r.loc["cpu_gpu_strix", "worst_family"], "f")


if __name__ == "__main__":
    unittest.main()
