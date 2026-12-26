"""Running an experiment (evaluation.experiment): playing batches, the record of what was read, and what the public copy may import."""
import ast
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import fakes
import numpy as np

from qubo_portfolio import paths
from qubo_portfolio.evaluation.experiment import play, provenance
from qubo_portfolio.execution.simulate import Measured
from qubo_portfolio.scheduling.problem import Call, Planned, plan_of


class Play(unittest.TestCase):
    def setUp(self) -> None:
        batch = fakes.batch(np.random.default_rng(0), margins=False)
        self.batch, self.planned = batch, 0
        self.batches = {play.Setting(1, "x", 110): [batch.jobs] * 5}
        self.run: Any = SimpleNamespace(split="validation", measured=lambda b: Measured(b.F_hat, b.s_hat))
        self.truth: Any = SimpleNamespace(reader=lambda b, order: lambda j, c, N: np.full(11, 0.1 * (j + 1)))

    def plans(self, c, number, jobs):
        yield play.Attempt("both", self.batch, Planned(plan_of({"j0": [Call(0, "c0", 2)], "j1": [Call(1, "c1", 1)]}), 0.0), {"number": number})
        yield play.Attempt("one", self.batch, Planned(plan_of({"j0": [Call(0, "c0", 2)]}), 0.0))

    def test_every_batch_in_order_with_its_values(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            out = play.play(self.plans, self.batches, self.run, self.truth, Path(d), "code", workers=2)
        self.assertEqual([b for _, b in out], list(range(5)))
        self.assertEqual([o["both"]["extra"]["number"] for o in out.values()], list(range(5)))
        o = out[play.Setting(1, "x", 110), 3]
        self.assertEqual((o["both"]["values"], [c[:5] for c in o["both"]["calls"]]), ([0.1, 0.2], [[0, 0, 0, "c0", 2], [1, 1, 0, "c1", 1]]))
        self.assertEqual((o["one"]["values"], [c[0] for c in o["one"]["calls"]]), ([0.1, float(self.batch.zero_values[1])], [0]))   # no call: the zero assignment

    def test_finished_cells_are_kept_for_the_same_code_only(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            first = play.play(self.plans, self.batches, self.run, self.truth, Path(d), "code", workers=1)

            def refuse(*_):
                raise AssertionError("planned again")
            self.assertEqual(play.play(refuse, self.batches, self.run, self.truth, Path(d), "code", workers=1), first)
            with self.assertRaises(AssertionError):
                play.play(refuse, self.batches, self.run, self.truth, Path(d), "other code", workers=1)

    def test_a_kept_cell_belongs_to_its_batches_and_split(self) -> None:
        (c, members), = self.batches.items()
        key = play.cell_key("code", "validation", c, members)
        self.assertEqual(key, play.cell_key("code", "validation", c, list(members)))
        reordered = [members[0][::-1], *members[1:]]
        for other in (("code", "validation", c, reordered), ("code", "test", c, members),
                      ("code", "validation", c, members[:-1])):
            self.assertNotEqual(key, play.cell_key(*other))

        def refuse(*_):
            raise AssertionError("planned again")
        with tempfile.TemporaryDirectory() as d:
            play.play(self.plans, self.batches, self.run, self.truth, Path(d), "code", workers=1)
            with self.assertRaises(AssertionError):
                play.play(refuse, {c: reordered}, self.run, self.truth, Path(d), "code", workers=1)

    def test_a_run_that_was_stopped_gives_the_same_as_one_that_was_not(self) -> None:
        batches = {play.Setting(1, "x", B): [self.batch.jobs] * 3 for B in (110, 120)}
        with tempfile.TemporaryDirectory() as d:
            whole = play.play(self.plans, batches, self.run, self.truth, Path(d), "code", workers=1)
            (Path(d) / "1_x_120.json").unlink()
            self.assertEqual(play.play(self.plans, batches, self.run, self.truth, Path(d), "code", workers=1), whole)


class Provenance(unittest.TestCase):
    def test_files_read_are_recorded_and_a_change_is_found(self) -> None:
        with tempfile.TemporaryDirectory() as d, mock.patch.object(paths, "OUTPUTS", Path(d) / "results"), mock.patch.object(paths, "REPO", Path(d)):
            first, own = Path(d) / "results/a", Path(d) / "results/b.parts"
            provenance.write_files(first, {"x.txt": "1"}, provenance.Reads().record())
            own.mkdir()
            (own / "part").write_text("temporary")
            reads = provenance.Reads()
            _ = (first / "x.txt").read_text(), (own / "part").read_text()
            (first / "written").write_text("not read")
            made = reads.record(without=own)
            self.assertEqual(list(made["inputs"]), ["results/a/x.txt"])
            second = Path(d) / "results/b"
            provenance.write_files(second, {"y.txt": "2"}, made)
            self.assertEqual(provenance.trace(second)[1], 0)
            self.assertIn("results/a   ", "\n".join(provenance.trace(second)[0]))
            (first / "x.txt").write_text("changed")
            self.assertEqual(provenance.trace(second)[1], 2)   # as an input of b, and as the file of a
            self.assertNotIn(str(Path.home()), json.dumps(made))


class Public(unittest.TestCase):
    def test_nothing_public_imports_a_private_experiment(self) -> None:
        for path in [*(paths.REPO / "src").rglob("*.py"), *(paths.REPO / "tests").rglob("*.py"), *(paths.REPO / "experiments/paper").rglob("*.py")]:
            for node in ast.walk(ast.parse(path.read_text())):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
                for n in names:
                    self.assertFalse(n.startswith("experiments") and not n.startswith("experiments.paper"), f"{path}: {n}")


if __name__ == "__main__":
    unittest.main()
