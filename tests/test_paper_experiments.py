"""The setups of the paper's experiments: methods, names and batches (without data of the runs)."""
import unittest

from experiments.paper.double_load import setup as double_load
from experiments.paper.live import setup as live
from experiments.paper.main import setup as main
from experiments.paper.oracle import setup as oracle

from qubo_portfolio.evaluation.export import METHODS



class Setups(unittest.TestCase):
    known = main.Known(lambda job, configuration: 5, {}, main.Recipe.parse("all:SA/CPU|bSB/CUDA"), {}, 100.0)

    def test_every_method_of_the_paper_with_its_own_planner(self) -> None:
        self.assertEqual(list(main.ROWS), list(METHODS))
        planners = {m: r.planner(self.known) for m, r in main.ROWS.items()}
        for a in ("SA", "bSB", "dSB", "tabu"):   # each queue its own algorithm
            self.assertEqual(getattr(planners[f"queue+{a}"], "algorithm"), a)
        self.assertEqual({getattr(planners[f"{m}+forest"], "transfer") for m in ("copies", "copies_from_empty", "copies_from_greedy")}, {True})
        self.assertFalse(getattr(planners["copies_no_transfer+forest"], "transfer"))
        self.assertEqual(getattr(getattr(planners["copies_from_greedy+knn"], "start"), "planning_ms"), 100.0)

    def test_predictor_and_charge_belong_together(self) -> None:
        for name, m in main.ROWS.items():
            self.assertEqual(m.predictor, METHODS[name].predictor)
            if m.predictor and m.decision != main.MEAN_SEARCH:
                self.assertEqual(m.decision[0], main.PREDICTORS[m.predictor], name)

    def test_numbers_of_batches(self) -> None:
        def count(batches):
            return sum(len(b) for b in batches.values())
        self.assertEqual([count(main.all_batches(s)) for s in main.SPLITS], [7920, 8045])
        self.assertEqual(count(oracle.all_batches()), 8045)
        self.assertEqual(count(double_load.all_batches("validation")) + count(double_load.all_batches("test")), 21450 // 6)
        self.assertEqual({c.workload for c in double_load.all_batches("test")}, {2})
        self.assertEqual({c.layout for c in live.all_batches("test")}, set(double_load.LAYOUTS))


if __name__ == "__main__":
    unittest.main()
