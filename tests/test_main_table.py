"""The main table on a constructed set of batches, and the export's list of methods."""
import unittest

import numpy as np
import pandas as pd

from qubo_portfolio.evaluation import export, main_table
from qubo_portfolio.evaluation.results import methods


def table():
    """Two layouts (4 and 2 batches), one deadline; the chosen method loses 1 everywhere, method k loses 1 + k (k + 2 on layout b)."""
    index = pd.MultiIndex.from_tuples([("a", 500, i) for i in range(4)] + [("b", 500, i) for i in range(2)], names=["layout", "deadline_ms", "batch"])
    return pd.DataFrame({m: [1. + k] * 4 + [1. + k + (k > 0)] * 2 for m, k in zip(main_table.MAIN_TABLE, (5, 4, 3, 2, 1, 0))}, index=index)


class MainTable(unittest.TestCase):
    def test_layouts_weigh_the_same(self):
        T = main_table.means(table())
        self.assertEqual(T.loc["static_portfolio", 500], 6.5)   # (6 + 7) / 2, not the mean over the six batches
        self.assertEqual(T.loc["static_portfolio", "mean"], 6.5)

    def test_differences_to_the_chosen_method(self):
        D = main_table.differences(table()).set_index("method")
        self.assertEqual(list(D.index), list(main_table.MAIN_TABLE[:-1]))
        self.assertEqual(D.difference["static_portfolio"], 5.5)
        np.testing.assert_array_equal(D[["low", "high"]].loc["static_portfolio"], [5.5, 5.5])   # constant within a layout
        self.assertTrue((D.cells_lower == 2).all())

    def test_sources_cover_the_export(self):
        run = {export.method(export.run_policy(*p).id) for p in methods.IN_RUN}
        studies = {*methods.FIXED.values(), *(f"pairs_first_modos+{p}" for p in ("forest", "knn")),
                   *(f"{s}+{p}" for s in methods.STARTS.values() for p in ("forest", "knn"))}
        self.assertFalse(run & studies)
        self.assertEqual(run | studies, set(export.METHODS))


if __name__ == "__main__":
    unittest.main()
