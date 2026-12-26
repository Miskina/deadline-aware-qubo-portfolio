"""The comparison of new with stored results (tests/gates/gate_experiment.py): a missing value and a changed plan must fail."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from qubo_portfolio import paths

sys.path.insert(0, str(paths.REPO / "tests/gates"))
import gate_experiment as gate  # noqa: E402

COUNTS = dict.fromkeys(("launched", "read", "profile_end"), "Int64")   # as write.read_calls gives them: missing is <NA>
KEY = dict(study="main", protocol="simulated", split="test", workload=1, layout="x", deadline_ms=500, batch=0, policy="P")


def plan(*calls: tuple[int, int, str, int]) -> pd.DataFrame:
    """(position, device, configuration, count) of every call."""
    return pd.DataFrame([dict(**KEY, position=p, instance=f"j{p}", device=d, configuration=c, planned=n, launched=n, read=n, profile_end=100) for p, d, c, n in calls]).astype(COUNTS)


def failures(stored: pd.DataFrame, new: pd.DataFrame, executed: bool = True) -> int:
    check = gate.Checks()
    with contextlib.redirect_stdout(io.StringIO()):
        gate.same_calls(check, stored, new, {"P"}, {"P"} if executed else set())
    return check.failed


class Calls(unittest.TestCase):
    stored = plan((0, 0, "a", 5), (0, 1, "b", 7), (1, 1, "b", 3))

    def test_the_order_in_the_table_does_not_matter(self) -> None:
        self.assertEqual(failures(self.stored, plan((1, 1, "b", 3), (0, 1, "b", 7), (0, 0, "a", 5))), 0)

    def test_every_change_of_a_plan_is_found(self) -> None:
        for name, new in {"devices swapped": plan((0, 1, "a", 5), (0, 0, "b", 7), (1, 1, "b", 3)), "count": plan((0, 0, "a", 5), (0, 1, "b", 8), (1, 1, "b", 3)),
                          "configuration": plan((0, 0, "a", 5), (0, 1, "c", 7), (1, 1, "b", 3)), "call missing": plan((0, 0, "a", 5), (0, 1, "b", 7)),
                          "call twice": plan((0, 0, "a", 5), (0, 0, "a", 5), (0, 1, "b", 7), (1, 1, "b", 3)),
                          "jobs swapped": plan((1, 0, "a", 5), (0, 1, "b", 7), (0, 1, "b", 3))}.items():
            with self.subTest(name):
                self.assertGreater(failures(self.stored, new), 0)
        self.assertGreater(failures(self.stored, self.stored.assign(read=[5, 6, 3])), 0)

    def test_repeated_calls_count_as_often_as_they_are_repeated(self) -> None:
        A, B = (0, 0, "a", 5), (0, 1, "b", 7)
        self.assertEqual(failures(plan(A, B, A), plan(A, A, B)), 0)
        self.assertGreater(failures(plan(A, A, B), plan(A, B, B)), 0)
        self.assertGreater(failures(plan(A, A, B), plan(A, B)), 0)
        self.assertGreater(failures(plan(A, B), plan(A, A, B)), 0)

    def test_counts_without_a_profile_end_are_compared_as_they_are(self) -> None:
        stored = self.stored.assign(profile_end=pd.array([pd.NA] * 3, "Int64"))
        self.assertEqual(failures(stored, stored), 0)
        self.assertGreater(failures(stored, stored.assign(read=pd.array([4, 7, 3], "Int64"))), 0)
        self.assertGreater(failures(stored, stored.assign(launched=pd.array([4, 7, 3], "Int64"))), 0)

    def test_a_missing_count_is_a_failure(self) -> None:
        gone = pd.array([pd.NA, 7, 3], "Int64")
        for column in ("launched", "read"):
            for stored, new in ((self.stored.assign(**{column: gone}), self.stored), (self.stored, self.stored.assign(**{column: gone})),
                                (self.stored.assign(**{column: gone}), self.stored.assign(**{column: gone}))):
                self.assertGreater(failures(stored, new), 0, column)
        planned_only = self.stored.assign(launched=pd.array([pd.NA] * 3, "Int64"), read=pd.array([pd.NA] * 3, "Int64"))
        self.assertEqual(failures(planned_only, self.stored, executed=False), 0)
        self.assertGreater(failures(planned_only, self.stored), 0)

    def test_reads_are_compared_up_to_the_end_of_the_stored_profile(self) -> None:
        cut = self.stored.assign(planned=200, launched=200, read=100)
        self.assertEqual(failures(cut, cut.assign(read=200)), 0)


class Missing(unittest.TestCase):
    def test_a_value_missing_where_one_is_stored_is_found(self) -> None:
        t = pd.DataFrame({"policy": ["P", "Q"], "loss": [1.0, 2.0], "moves": [3.0, None]})
        self.assertEqual(gate.missing(t, ["loss", "moves"], {"moves": {"P"}}), [])
        self.assertTrue(gate.missing(t.assign(loss=[1.0, None]), ["loss"], {}))
        self.assertTrue(gate.missing(t.assign(moves=None), ["moves"], {"moves": {"P"}}))
        self.assertTrue(gate.missing(t, ["moves"], {"moves": set()}))


class Trial(unittest.TestCase):
    def run_gate(self, new: Path, trial: str = "1") -> bool:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return gate.main(["main", str(new / "stored"), str(new), "--trial", trial])

    def test_a_trial_without_results_fails(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(self.run_gate(Path(d) / "absent"))
            (Path(d) / "main/validation").mkdir(parents=True)
            self.assertFalse(self.run_gate(Path(d)))

    def test_a_trial_has_at_least_one_batch(self) -> None:
        for n in ("0", "-1"):
            with self.assertRaises(SystemExit):
                self.run_gate(Path("anywhere"), n)

    def test_one_split_is_enough(self) -> None:
        with tempfile.TemporaryDirectory() as d, mock.patch.object(gate, "same_tables") as tables, mock.patch.object(gate, "same_calls"), \
                mock.patch.object(gate.write, "read_calls", return_value=plan((0, 0, "a", 5))):
            (Path(d) / "main/test").mkdir(parents=True)
            (Path(d) / "main/test/batches.csv.gz").touch()
            self.assertTrue(self.run_gate(Path(d)))
            self.assertEqual([c.args[2].name for c in tables.call_args_list], ["test"])

    def compared(self, experiment: str, policy: str, change: dict[str, int]) -> bool:
        """The verdict of a trial of one batch where the new results hold three, of which `change` alters the calls {column: batch}."""
        stored = pd.concat([plan((0, 0, "a", 5), (0, 1, "b", 7)).assign(batch=b, policy=policy) for b in range(3)], ignore_index=True)
        new = stored.copy()
        for column, batch in change.items():
            new.loc[new.batch == batch, column] += 1
        with tempfile.TemporaryDirectory() as d, mock.patch.object(gate, "same_tables"), mock.patch.dict(gate.PLANS, {experiment: ({policy}, {policy})}), \
                mock.patch.object(gate.write, "read_calls", side_effect=lambda folder: new if folder.is_relative_to(Path(d).resolve() / "new") else stored), \
                contextlib.redirect_stdout(io.StringIO()):
            split = Path(d) / "new" / experiment / "test"
            split.mkdir(parents=True)
            (split / "batches.csv.gz").touch()
            return gate.main([experiment, str(Path(d) / "stored"), str(Path(d) / "new"), "--trial", "1"])

    def test_a_trial_compares_the_calls_of_its_batches_only(self) -> None:
        for experiment in gate.PLANS:
            with self.subTest(experiment):
                self.assertTrue(self.compared(experiment, "P", {}))
                self.assertTrue(self.compared(experiment, "P", {"planned": 1}))   # a batch outside the trial
                self.assertFalse(self.compared(experiment, "P", {"planned": 0}))
                self.assertFalse(self.compared(experiment, "P", {"read": 0}))


if __name__ == "__main__":
    unittest.main()
