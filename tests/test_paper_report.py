"""The report of experiments/paper/report on the paper's stored results: it is made without the paper's own tables, figures and losses, and
the gate of its tables sees one changed loss. Needs the data and results/stored; about a minute and a half."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from qubo_portfolio import paths
from qubo_portfolio.evaluation.export import METHODS
from qubo_portfolio.evaluation.results import write

STORED, SCRIPTS = paths.OUTPUTS / "stored", ("tables", "figures", "numbers", "conclusions")
ALLOWED = [str(p.relative_to(paths.DATA)) for p in (   # of the paper's results: measured times and inputs, the static portfolio's recipes and the named exceptions
    *(paths.RUN / f for f in ("batch_features.csv", "batch_plan.csv", "overhead_plan.csv", "protocol.json", "validation/instances.txt", "test/instances.txt",
                              "test/estimates/estimates.csv", "test/decision_cost/decisions.csv")),
    paths.DOUBLE_LOAD / "decision_time/charge.csv", paths.BASELINES / "test/choice.csv",
    paths.MODOS / "validation/jobs.csv.gz", paths.STUDIES / "reuse_of_draws/test/batches.csv")]
ANSWERS = ["results", str(paths.PAPER_RECORDS.relative_to(paths.DATA))]
ANSWER_FILES = ["score_batches.csv", "score_calls.csv", "score_jobs.csv", "reading.txt", "summary.csv", "tests.csv"]   # in the live runs and device checks

WITHOUT_ANSWERS = """
import json, os, runpy, sys
data, answers, files, allowed = json.loads(sys.argv[1])
def refuse(event, args):
    if event == "open" and isinstance(args[0], (str, os.PathLike)):
        path = os.path.relpath(os.path.abspath(os.fspath(args[0])), data)
        if not path.startswith("..") and path not in allowed and (path.startswith(tuple(a + os.sep for a in answers)) or os.path.basename(path) in files):
            raise PermissionError(f"an answer of the paper: {path}")
sys.addaudithook(refuse)
sys.argv = sys.argv[2:]
runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
"""


def with_one_changed_loss(folder: Path) -> Path:
    """The stored results, but one job of the static portfolio with two jobs per device is 10 points worse, and so is its batch."""
    changed = folder / "results"
    changed.mkdir()
    for experiment in ("main", "oracle", "objectives", "live"):
        (changed / experiment).symlink_to(STORED / experiment)
    (changed / "double_load").mkdir()
    (changed / "double_load/validation").symlink_to(STORED / "double_load/validation")
    batches, jobs, manifest = write.read(STORED / "double_load/test")
    b = batches.index[(batches.policy == METHODS["static_portfolio"].id) & (batches.deadline_ms == 500)][0]
    one = (jobs[["policy", "layout", "deadline_ms", "batch"]] == batches.loc[b, ["policy", "layout", "deadline_ms", "batch"]]).all(axis=1)
    j = jobs.loc[one].loss.idxmax()
    jobs.loc[j, "loss"] += 10
    batches.loc[b, "loss"] = jobs.loc[j, "loss"]
    write.write(changed / "double_load/test", batches, jobs, manifest)
    return changed


MISSING = [str(p) for p in (paths.RUN / "protocol.json", *(STORED / f"{x}/manifest.json" for x in (
    "main/validation", "main/test", "double_load/validation", "double_load/test", "oracle/test", "objectives/validation", "live/validation", "live/test")))
    if not p.is_file()]


@unittest.skipIf(MISSING, f"needs the data and all of results/stored; missing: {', '.join(MISSING)}")
class Report(unittest.TestCase):
    folder: tempfile.TemporaryDirectory
    said: dict[str, tuple[int, str]]

    @classmethod
    def setUpClass(cls) -> None:
        """The four scripts with the answers out of reach, and the tables of the changed results, at once."""
        cls.folder = tempfile.TemporaryDirectory()
        top = Path(cls.folder.name)
        changed = with_one_changed_loss(top)
        rule = json.dumps([str(paths.DATA), ANSWERS, ANSWER_FILES, ALLOWED])

        def start(script: str, results: Path, out: str) -> subprocess.Popen[str]:
            command = [sys.executable, "-c", WITHOUT_ANSWERS, rule, f"experiments.paper.report.{script}", str(results), "--out", str(top / out), "--workers", "1"]
            return subprocess.Popen(command, cwd=paths.REPO, env=dict(os.environ, OMP_NUM_THREADS="1"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        running = {s: start(s, STORED, "report") for s in SCRIPTS} | {"changed": start("tables", changed, "changed")}
        cls.said = {}
        for name, p in running.items():
            text = p.communicate()[0]
            cls.said[name] = p.returncode, text

    @classmethod
    def tearDownClass(cls) -> None:
        cls.folder.cleanup()

    def gate(self, name: str, report: str) -> tuple[int, str]:
        r = subprocess.run([sys.executable, f"tests/gates/{name}.py", str(Path(self.folder.name) / report)], cwd=paths.REPO, capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    def test_it_is_made_without_the_answers_and_equals_them(self) -> None:
        for script in SCRIPTS:
            self.assertEqual(self.said[script][0], 0, self.said[script][1])
        for name in ("gate_paper_tables", "gate_paper_figures", "gate_paper_numbers", "gate_conclusions"):
            code, said = self.gate(name, "report")
            self.assertEqual(code, 0, said)

    def test_the_answers_were_out_of_reach(self) -> None:
        rule = json.dumps([str(paths.DATA), ANSWERS, ANSWER_FILES, ALLOWED])
        r = subprocess.run([sys.executable, "-c", WITHOUT_ANSWERS, rule, "tokenize", str(paths.PAPER_TABLES / "main_rows.tex")], capture_output=True, text=True)
        self.assertIn("an answer of the paper", r.stderr)

    def test_one_changed_loss_changes_the_report_and_fails_the_gate(self) -> None:
        self.assertEqual(self.said["changed"][0], 0, self.said["changed"][1])
        report, changed = (Path(self.folder.name) / f / "tables" for f in ("report", "changed"))
        differ = {f.name for f in report.glob("*.tex") if f.read_text() != (changed / f.name).read_text()}
        self.assertEqual(differ, {"load_rows.tex", "more_jobs.tex"})
        code, said = self.gate("gate_paper_tables", "changed")
        self.assertEqual(code, 1, said)
        self.assertIn("GATE PAPER TABLES FAIL", said)


if __name__ == "__main__":
    unittest.main()
