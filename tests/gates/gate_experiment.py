"""Gate of an experiment run as a workflow (design note 29): only files are compared, nothing is planned and no experiment is imported.

    python tests/gates/gate_experiment.py objectives results/stored results/paper_quick

new = stored   every column of the batch, job and extra tables that the stored results have, every row, exact (search times are
               measurements: the new run has none)
records        no file of either version differs from the one its manifest names, back to the data index
paper          the report made from the stored results is the stored one, and its table has the paper's digits; so, by the first check, has
               the report made from the new results"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from qubo_portfolio import paths
from qubo_portfolio.data.tables import read_exact
from qubo_portfolio.evaluation.experiment.provenance import trace
from qubo_portfolio.evaluation.results import write
from qubo_portfolio.evaluation.results.tables import JOB, RESULT

SPLIT = {"objectives": ("validation",)}
MEASURED = {"search_ms"}


class Checks:
    def __init__(self) -> None:
        self.failed = 0

    def __call__(self, what: str, wrong: int, n: int, first: object = "") -> None:
        self.failed += wrong > 0 or n == 0
        print(f"  {what:58s} {n - wrong:>8d} / {n:<8d}" + (f"  FIRST DIFFERENCE: {first}" if wrong else ""), flush=True)

    def lines(self, what: str, mine: list[str], theirs: list[str]) -> None:
        differ = [(a, b) for a, b in zip(mine, theirs) if a.rstrip() != b.rstrip()]
        self(what, len(differ) + abs(len(mine) - len(theirs)), max(len(mine), len(theirs)), differ[:1] or "the number of lines")


def same_tables(check: Checks, paper: Path, new: Path) -> None:
    (bq, jq, _), (bf, jf, _) = write.read(paper), write.read(new)
    for name, q, f, key in (("batches", bq, bf, RESULT), ("jobs", jq, jf, JOB), ("extra", write.read_extra(paper), write.read_extra(new), RESULT)):
        key = [k for k in key if k != "run"]
        q, f = (t.drop(columns=["run", "source"], errors="ignore").sort_values(key).reset_index(drop=True) for t in (q, f))
        rows = len(q) == len(f) and all((q[k].to_numpy() == f[k].to_numpy()).all() for k in key)
        check(f"{name}: the same rows", int(not rows), 1, f"{len(q)} and {len(f)}")
        for c in [c for c in q if rows and c not in key and c not in MEASURED and not bool(q[c].isna().all())]:
            differ = np.flatnonzero([not (a == b or (pd.isna(a) and pd.isna(b))) for a, b in zip(q[c], f[c])])
            check(f"{name}: {c}", len(differ), len(q), f"row {differ[0]}: {q[c][differ[0]]!r} and {f[c][differ[0]]!r}" if len(differ) else "")


def objectives(check: Checks, paper: Path, new: Path) -> None:
    original = paths.STUDIES / "objectives/validation"
    old = (original / "summary.txt").read_text().rstrip("\n").split("\n")[2:-2]   # without the study's own checks and its running time
    check.lines("stored report: summary.txt, lines", (paper / "report/summary.txt").read_text().rstrip("\n").split("\n"), old)
    old_losses = read_exact(original / "batches.csv").rename(columns={"factor": "workload", "budget_ms": "deadline_ms"}).melt(["workload", "layout", "deadline_ms", "batch"], var_name="policy", value_name="old")
    m = write.read(paper / "validation")[0].merge(old_losses, on=["workload", "layout", "deadline_ms", "batch", "policy"], how="outer")
    check("stored batches.csv: batch losses", int((m.loss != m.old).sum()), len(old_losses))
    printed = {("average", "one"): ("0.170", "0.362"), ("average", "several"): ("0.136", "0.327"), ("mean", "one"): ("0.170", "0.366"), ("mean", "several"): ("0.124", "0.317"),
               ("mean, no tie step", "several"): ("0.142", "0.392"), ("largest", "one"): ("0.168", "0.366"), ("largest", "several"): ("0.120", "0.305")}   # tab:objectives
    for name, folder in (("paper", paper), ("new", new)):
        t = read_exact(folder / "report/table.csv").set_index(["objective", "calls"])
        ours = {k: tuple(f"{x:.3f}" for x in t.loc[k]) for k in t.index}
        check(f"the paper's table, digits ({name})", sum(ours.get(k) != v for k, v in printed.items()), len(printed), ours)
    check.lines("conclusion.txt, stored and new, lines", *((f / "report/conclusion.txt").read_text().split("\n") for f in (paper, new)))


def main() -> bool:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("experiment", choices=list(SPLIT))
    a.add_argument("paper", type=Path)
    a.add_argument("new", type=Path)
    args = a.parse_args()
    check, paper, new = Checks(), args.paper.resolve() / args.experiment, args.new.resolve() / args.experiment
    for split in SPLIT[args.experiment]:
        same_tables(check, paper / split, new / split)
    for folder in (paper, new):
        lines, wrong = trace(folder / "report")
        check(f"records: {folder.parent.name}", wrong, len(lines), [x for x in lines if "CHANGED" in x][:1])
    {"objectives": objectives}[args.experiment](check, paper, new)
    print(f"GATE EXPERIMENT {args.experiment.upper()} {'FAIL' if check.failed else 'PASS'}")
    return not check.failed


if __name__ == "__main__":
    sys.exit(not main())
