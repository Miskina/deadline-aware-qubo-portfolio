"""Gate of a report's tables: all 19 result tables of the paper, line by line, exact, and the values behind five of them against the
paper's records: energy examples, device checks, decisions that ended late, bootstrap groups.

    .venv/bin/python tests/gates/gate_paper_tables.py results/paper_quick/paper"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from paper_inputs import Tally, paper_tables, report_folder, table_lines  # noqa: E402

from qubo_portfolio import paths  # noqa: E402
from qubo_portfolio.evaluation.paper import energy_examples, readable, study_tables  # noqa: E402

CHOSEN = ("et_q_plain", "cp_Et")


def compare_tables(folder, tally):
    paper = paper_tables()
    tally.check("the tables", sorted(f.stem for f in folder.glob("*.tex")), sorted(paper))
    for name, theirs in paper.items():
        file = folder / f"{name}.tex"
        ours = table_lines(file) if file.is_file() else []
        tally.lines(f"{name}.tex, lines", ours, theirs)
        if ours:
            text = readable.as_text("\n".join(ours))
            tally.check("tables as text: the cells of the LaTeX", (folder / f"{name}.txt").read_text().startswith(text), True, name)


def compare_values(folder, tally):
    ours, theirs = (common.read_csv(f).set_index("job") for f in (folder / "energy_examples.csv", paths.ENERGY_EXAMPLES))
    for job in theirs.index:
        for c in energy_examples.COLUMNS:
            tally.check("energy examples, values", ours.at[job, c], theirs.at[job, c], f"{job} {c}")
    late = common.read_csv(folder / "late_decisions.csv").set_index(["layout", "batch", "deadline_ms"])
    replay = common.read_csv(paths.RUN / "test/quantities/overrun.csv")
    replay = replay.loc[(replay.model == CHOSEN[0]) & (replay.policy == CHOSEN[1])]
    for layout, b, B, shortened, lost in zip(replay.layout, replay.batch, replay.budget_ms, replay.lost_sweep, replay.no_read):
        d = late.loc[(layout, b, B)]
        tally.check("late decisions run again: calls shortened, jobs without draws", (d.shortened, d.lost), (shortened, lost), f"{layout} {b} {B}")
    tally.check("late decisions run again: as many", len(late), len(replay))
    for name, record, keys in (("device_check", "summary", ["algorithm", "run"]), ("device_check_tests", "tests", ["algorithm", "run", "metric"])):
        x = common.read_csv(folder / f"{name}.csv").set_index(keys)
        for date in ("2026-12-06", "2026-12-18_tabu"):
            want = common.read_csv(paths.DEVICE_CHECKS / date / f"{record}.csv").set_index(keys)
            for key in want.index:
                for c in x.columns:
                    tally.check(f"device check: {record}", x.at[key, c], want.at[key, c], f"{date} {key} {c}")


def compare_groups(folder, tally):
    """Three cells of the paper were rounded twice; the table has them as printed, and here is what they are."""
    x = common.read_csv(folder / "bootstrap_groups.csv")
    tally.check("bootstrap groups: intervals", len(x), len(study_tables.GROUPS) * len(study_tables.COMPARED))
    tally.check("bootstrap groups: every upper end positive", bool((x.high > 0).all()), True)
    noted = (folder / "bootstrap_groups.txt").read_text()
    for note in study_tables.rounded_twice(x):
        tally.check("bootstrap groups: cells rounded twice are noted in the report", note in noted, True, note)
        tally.notes.append(note)


def main():
    tally = Tally()
    folder = report_folder(__doc__, "tables", tally) / "tables"
    compare_tables(folder, tally)
    compare_values(folder, tally)
    compare_groups(folder, tally)
    return not tally.close("PAPER TABLES")


if __name__ == "__main__":
    sys.exit(main())
