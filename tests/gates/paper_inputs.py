"""What the gates of a report share: the report's folder (their argument), the paper's tables, and a tally that keeps every difference.
A report is made by experiments/paper/report from a results folder; the gates only compare its files with the paper's."""
import argparse
from pathlib import Path

from qubo_portfolio import paths
from qubo_portfolio.evaluation.experiment import provenance

TYPED = Path(__file__).with_name("paper_typed_tables")   # the tables the paper has in its text and not in files of their own


class Tally:
    """Counts of equal items per check, and the first differences of each."""

    def __init__(self, shown=5):
        self.n, self.differences, self.notes, self.shown = {}, {}, [], shown

    def check(self, what, mine, theirs, where=""):
        self.n[what] = self.n.get(what, 0) + 1
        if mine != theirs:
            self.differences.setdefault(what, []).append(f"{where}: ours {mine!r}, the paper's {theirs!r}")

    def lines(self, what, mine, theirs):
        for i in range(max(len(mine), len(theirs))):
            a, b = (x[i] if i < len(x) else None for x in (mine, theirs))
            self.check(what, a, b, f"line {i + 1}")

    def close(self, name):
        """Prints the counts; True if everything is equal and something was compared."""
        for what, n in self.n.items():
            bad = self.differences.get(what, [])
            print(f"  {what:74s} {n - len(bad):>6d} / {n:<6d}")
            for d in bad[:self.shown]:
                print(f"      {d}")
        for note in self.notes:
            print(f"  note: {note}")
        ok = bool(self.n) and not self.differences
        print(f"GATE {name} {'PASS' if ok else 'FAIL'}")
        return ok


def report_folder(description, part, tally):
    """The gate's only argument, e.g. results/paper_quick/paper. Stops unless every file of this part is there as it was made."""
    a = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("report", type=Path, help="a report's folder, e.g. results/paper_quick/paper")
    folder = a.parse_args().report
    manifest = folder / (f"{part}/manifest.json" if part in ("tables", "figures") else f"{part}.manifest.json")
    if wrong := provenance.changed(manifest) if manifest.is_file() else [manifest.name]:
        print(f"  missing, or changed after the report was made: {', '.join(wrong)}\nGATE FAIL")
        raise SystemExit(1)
    tally.check("files as they were made", True, True)
    return folder


def table_lines(file):
    """A table file without its leading comment lines."""
    lines = file.read_text().splitlines()
    while lines and lines[0].startswith("%"):
        lines.pop(0)
    return lines


def paper_tables():
    """{name: lines} of the paper's 19 result tables."""
    files = [paths.PAPER_TABLES / f"{n}.tex" for n in (
        "main_rows", "load_rows", "policies_rows", "contrasts_rows", "layouts_rows", "layouts_ci_rows", "distribution_rows", "joint_rows", "start_rows",
        "selection_ranks", "regret_rows", "decision_final", "energy_examples", "instances", "device_check")]
    return {f.stem: table_lines(f) for f in [*files, *sorted(TYPED.glob("*.tex"))]}
