"""Gate of a report's conclusions: every statement of the paper must hold, and the verdict of every hypothesis at every deadline must be the
one in conclusions_expected.txt.

    .venv/bin/python tests/gates/gate_conclusions.py results/paper_quick/paper"""
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_inputs import Tally, report_folder  # noqa: E402

EXPECTED = Path(__file__).with_name("conclusions_expected.txt")


def main():
    tally = Tally(shown=50)
    summary, _, details = (report_folder(__doc__, "conclusions", tally) / "conclusions.txt").read_text().partition("\nDetails\n")
    expected = EXPECTED.read_text()
    tally.lines("lines of the summary", summary.splitlines(), expected.splitlines())
    statements = [x.strip() for x in details.splitlines() if x.startswith(("  [holds] ", "  [DOES NOT HOLD] "))]
    for s in statements:
        tally.check("statements of the paper that hold", s.startswith("[holds]"), True, s)
    tally.check("as many statements", len(statements), sum(map(int, re.findall(r"of (\d+) hold$", expected, re.M))))
    return not tally.close("CONCLUSIONS")


if __name__ == "__main__":
    sys.exit(main())
