"""The setups of experiments/planner_variants against a literal copy of design note 12 (WF1, WF3)."""
import importlib.util
import unittest
from pathlib import Path

from qubo_portfolio.scheduling import local_search as ls
from qubo_portfolio.scheduling import waterfill

_FILE = Path(__file__).resolve().parents[1] / "experiments" / "planner_variants" / "variants.py"
_SPEC = importlib.util.spec_from_file_location("planner_variants", _FILE)
assert _SPEC is not None and _SPEC.loader is not None
variants = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(variants)

A, F = waterfill.all_pairs, waterfill.fitting_pairs
lower, run_, written, fixed_ = waterfill.lower_each_device, waterfill.share_as_run, waterfill.share_as_written, waterfill.share_with_margins


class PlannerVariants(unittest.TestCase):
    def test_water_filling(self):
        expected = {"original": (A, (lower, run_)), "corrected": (A, (lower, fixed_)), "refined": (F, (lower, fixed_)),
                    "paper": (F, (written,)), "paper_lowered": (F, (lower, written)), "basic": (F, ()),
                    "original_unlowered": (A, (run_,))}
        self.assertEqual(set(variants.WATER_FILLING), set(expected))
        for name, (reference, refine) in expected.items():
            w = variants.WATER_FILLING[name]
            self.assertIs(w.reference, reference, name)
            self.assertEqual(w.refine, refine, name)
        d = waterfill.WaterFilling()
        self.assertEqual((d.reference, d.refine), expected["original"])
        for question, (a, b, _) in variants.WATER_FILLING_COMPARISONS.items():
            self.assertIn(a, variants.WATER_FILLING, question)
            self.assertIn(b, variants.WATER_FILLING, question)

    def test_local_search(self):
        expected = {"original": (A, (lower,)), "basic": (A, ()), "after_sharing_as_run": (A, (lower, run_)),
                    "after_sharing_corrected": (A, (lower, fixed_)), "fitting": (F, (lower,))}
        self.assertEqual(set(variants.STARTS), set(expected))
        for name, (reference, refine) in expected.items():
            w = variants.STARTS[name]
            self.assertIs(w.reference, reference, name)
            self.assertEqual(w.refine, refine, name)
        d = ls.LocalSearch().start
        assert isinstance(d, waterfill.WaterFilling)
        self.assertEqual((d.reference, d.refine), expected["original"])
        for name, (start, reference) in variants.LOCAL_SEARCHES.items():
            self.assertIn(start, variants.STARTS, name)
            v = variants.local_search(name, transfer=False)
            self.assertIs(v.start, variants.STARTS[start], name)
            self.assertIs(v.reference, reference, name)
            self.assertIs(v.transfer, False, name)
        self.assertEqual(variants.LOCAL_SEARCHES["original"], ("original", A))
        self.assertEqual(variants.LOCAL_SEARCHES["fitting_candidates"], ("original", F))
        self.assertEqual(variants.LOCAL_SEARCHES["fitting_both"], ("fitting", F))
        for question, (a, b, _) in variants.LOCAL_SEARCH_COMPARISONS.items():
            self.assertIn(a, variants.LOCAL_SEARCHES, question)
            self.assertIn(b, variants.LOCAL_SEARCHES, question)
        for q in ("C3 for the start", "D1", "C4 in LS", "C4 jointly"):
            self.assertIn(q, variants.LOCAL_SEARCH_COMPARISONS)


if __name__ == "__main__":
    unittest.main()
