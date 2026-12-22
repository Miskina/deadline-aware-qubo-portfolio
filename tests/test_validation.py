"""Results that lack something, or were made on other jobs, are refused (design note 30)."""
import unittest

import numpy as np
import pandas as pd

from qubo_portfolio.data import batches, portfolio
from qubo_portfolio.evaluation.results.tables import SEP, TableError
from qubo_portfolio.evaluation.results.validation import THREE, check_observations, planned

POLICIES = ("ours", "other")


class Refused(unittest.TestCase):
    def setUp(self):
        self.expected = planned("live", "test", 1, THREE)
        self.rows = pd.DataFrame([(p, *c, b, SEP.join(jobs), .5, "family") for p in POLICIES for c, all_jobs in self.expected.items() for b, jobs in enumerate(all_jobs)],
                                 columns=pd.Index(["policy", "workload", "layout", "deadline_ms", "batch", "jobs", "loss", "worst_family"]))

    def refused(self, rows, why):
        with self.assertRaisesRegex(TableError, why):
            check_observations(rows, self.expected, POLICIES, "made up")

    def test_complete_results_pass_in_any_row_order(self):
        self.assertEqual(len(self.rows), 2 * 325)
        check_observations(self.rows, self.expected, POLICIES, "made up")
        check_observations(self.rows.sample(frac=1, random_state=0), self.expected, POLICIES, "made up")

    def test_a_layout_missing_from_every_policy(self):
        self.refused(self.rows[self.rows.layout != "cpu_gpu"], "missing: .*cpu_gpu")

    def test_one_batch_missing(self):
        self.refused(self.rows.drop(index=17), "324 batches, 325 expected; missing")

    def test_a_batch_replaced_by_a_copy_of_another(self):
        rows = self.rows.copy()
        rows.loc[17] = rows.loc[18]
        self.refused(rows, "twice")

    def test_an_unknown_batch(self):
        rows = self.rows.copy()
        rows.loc[17, "batch"] = 999
        self.refused(rows, "missing")
        self.refused(pd.concat([self.rows, rows.loc[[17]]]), "unexpected")

    def test_two_jobs_swapped_in_every_policy(self):
        rows = self.rows.copy()
        at = (rows.layout == "cpu_gpu") & (rows.batch == 3)
        rows.loc[at, "jobs"] = [SEP.join(reversed(x.split(SEP))) for x in rows.loc[at, "jobs"]]
        self.refused(rows, "other jobs")

    def test_the_other_split(self):
        with self.assertRaisesRegex(TableError, "other jobs"):
            check_observations(self.rows, planned("live", "validation", 1, THREE), POLICIES, "made up")

    def test_missing_loss_family_or_policy(self):
        for column, value, why in (("loss", np.nan, "finite"), ("loss", np.inf, "finite"), ("worst_family", None, "family")):
            rows = self.rows.copy()
            rows.loc[5, column] = value
            self.refused(rows, why)
        self.refused(self.rows[self.rows.policy == "ours"], "policies")


class Doubled(unittest.TestCase):
    def test_a_doubled_batch_is_two_ordinary_ones(self):
        """What the growth of the advantage rests on (claims.growth); only the last test batch of two devices has no partner."""
        for split in ("validation", "test"):
            for x in THREE:
                k = len(portfolio.layouts()[x])
                one, two = batches.stored("batches", split, k), batches.stored("double_batches", split, 2 * k)
                self.assertEqual([tuple(b) for b in two], [(*one[2 * b], *one[2 * b + 1]) for b in range(len(two))])
                self.assertEqual(len(one) - 2 * len(two), 1 if (split, x) == ("test", "cpu_gpu") else 0)


if __name__ == "__main__":
    unittest.main()
