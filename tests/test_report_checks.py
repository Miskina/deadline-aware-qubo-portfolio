"""The checks of a report and of made instances find what is wrong with them. Constructed files; no data needed except the settings table."""
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd

from qubo_portfolio import paths
from qubo_portfolio.data.index import sha256
from qubo_portfolio.evaluation.experiment import provenance
from qubo_portfolio.instances import generate

GATES = paths.REPO / "tests/gates"
EXPECTED = GATES / "paper_numbers_expected.csv"


def gate(name: str, folder: Path) -> tuple[int, str]:
    r = subprocess.run([sys.executable, str(GATES / f"{name}.py"), str(folder)], cwd=paths.REPO, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


class Numbers(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.rows = pd.read_csv(EXPECTED, dtype=str, keep_default_na=False).assign(here=lambda x: x.printed)

    def checked(self, rows: pd.DataFrame) -> int:
        rows.to_csv(self.folder / "numbers.csv", index=False)
        (self.folder / "numbers.txt").write_text("117 of the 117 numbers in the paper's text are the same here\n")
        files = {f: sha256(self.folder / f) for f in ("numbers.csv", "numbers.txt")}
        (self.folder / "numbers.manifest.json").write_text(json.dumps({"files": files}))
        return gate("gate_paper_numbers", self.folder)[0]

    def test_the_papers_numbers_pass(self) -> None:
        self.assertEqual(self.checked(self.rows), 0)

    def test_one_number_twice_instead_of_another_fails(self) -> None:
        self.rows.iloc[1] = self.rows.iloc[0]
        self.assertEqual(self.checked(self.rows), 1)

    def test_the_same_wrong_value_as_printed_and_computed_fails(self) -> None:
        self.rows.loc[3, ["printed", "here"]] = "99999"
        self.assertEqual(self.checked(self.rows), 1)

    def test_a_wrong_value_or_a_missing_number_fails(self) -> None:
        self.assertEqual(self.checked(self.rows.iloc[:-1]), 1)
        self.rows.loc[3, "here"] = "99999"
        self.assertEqual(self.checked(self.rows), 1)

    def test_a_file_deleted_or_changed_afterwards_fails(self) -> None:
        self.assertEqual(self.checked(self.rows), 0)
        (self.folder / "numbers.txt").write_text("117 of the 117 numbers in the paper's text are the same here\nmore\n")
        self.assertEqual(gate("gate_paper_numbers", self.folder)[0], 1)
        self.assertEqual(provenance.changed(self.folder / "numbers.manifest.json"), ["numbers.txt"])
        (self.folder / "numbers.manifest.json").unlink()
        self.assertEqual(gate("gate_paper_numbers", self.folder)[0], 1)


@unittest.skipUnless(paths.GENERATED_GENERATOR.is_file(), "needs the settings table of the data")
class Instances(unittest.TestCase):
    def test_one_changed_coefficient_fails_though_the_own_table_is_untouched(self) -> None:
        """Without the stored matrices, by the stored table's hashes alone, as in an installation that did not download them."""
        settings = generate.design()[:20]
        with tempfile.TemporaryDirectory() as top:
            folder = Path(top) / "instances"
            generate.generate(folder, settings, 2)
            self.assertEqual(self.differences(folder, [s.instance_id for s in settings]), [])
            file = folder / "generated/nqa_00007.npz"
            with np.load(file, allow_pickle=True) as x:
                content = dict(x)
            content["Q_data"][0] = np.nextafter(content["Q_data"][0], np.inf)
            np.savez_compressed(file, **content)
            self.assertEqual(self.differences(folder, [s.instance_id for s in settings]), ["Q and h have the stored hash"])

    @staticmethod
    def differences(folder: Path, names: list[str]) -> list[str]:
        """What the gate finds different, with the stored matrices out of sight."""
        sys.path.insert(0, str(GATES))
        gate_instances: Any = import_module("gate_instances")
        found: list[str] = []
        with mock.patch.object(gate_instances, "check", lambda what, same, of: found.append(what) if same != of else None), \
                mock.patch.object(gate_instances, "archived", lambda names: False), contextlib.redirect_stdout(io.StringIO()):
            gate_instances.coefficients(folder, names)
        return found


if __name__ == "__main__":
    unittest.main()
