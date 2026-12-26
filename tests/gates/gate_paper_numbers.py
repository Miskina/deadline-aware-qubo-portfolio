"""Gate of the numbers printed in the paper's text: a report must have every number of paper_numbers_expected.csv once, in order, and each
computed value must be the printed one. That list (file, the words around the number, the number) is independent of the report.

    .venv/bin/python tests/gates/gate_paper_numbers.py results/paper_quick/paper"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from paper_inputs import Tally, report_folder  # noqa: E402

EXPECTED = Path(__file__).with_name("paper_numbers_expected.csv")
COUNT = 117


def main():
    tally = Tally(shown=50)
    folder, paper = report_folder(__doc__, "numbers", tally), common.read_csv(EXPECTED, dtype=str, keep_default_na=False)
    tally.check("the paper's list: numbers", len(paper.drop_duplicates(["file", "quote"])), COUNT)
    x = common.read_csv(folder / "numbers.csv", dtype=str, keep_default_na=False)
    tally.lines("the report's list is the paper's", list(zip(x.file, x.quote, x.printed)), list(zip(paper.file, paper.quote, paper.printed)))
    for file, quote, printed, here in zip(paper.file, paper.quote, paper.printed, x.here):
        tally.check(f"printed in {file}", here, printed, quote)
    tally.check("numbers.txt says so", (folder / "numbers.txt").read_text().splitlines()[0], f"{COUNT} of the {COUNT} numbers in the paper's text are the same here")
    return not tally.close("PAPER NUMBERS")


if __name__ == "__main__":
    sys.exit(main())
