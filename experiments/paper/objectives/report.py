"""The study's table, summary and conclusion from its results, stored or new.

    python -m experiments.paper.objectives.report results/paper_quick/objectives/validation results/paper_quick/objectives/report"""
import argparse
from pathlib import Path

import pandas as pd

from experiments.paper.objectives import setup, summary
from qubo_portfolio.evaluation.conclusions import claims, report
from qubo_portfolio.evaluation.experiment.provenance import Reads, write_files
from qubo_portfolio.evaluation.results import write
from qubo_portfolio.evaluation.results.validation import check_observations

NAMES = {"policy": "row", "workload": "factor", "deadline_ms": "budget_ms", "planned_calls": "calls"}   # the summary's column names
TABLE = {"average": ("7 B one", "6 B several"), "mean": ("5 A one", "4 A several"), "mean, no tie step": (None, "3 A several plain"),
         "largest": ("2 E[max] one", "1 E[max] several")}   # objective: one call, several calls


def table(losses: pd.DataFrame) -> pd.DataFrame:
    """The paper's tab:objectives: the mean batch loss over the five deadlines, layouts weighted equally."""
    m = losses.groupby(["factor", "layout", "budget_ms"]).mean().groupby(["factor", "budget_ms"]).mean().groupby("factor").mean()
    return pd.DataFrame([{"objective": o, "calls": n, **{f"{w} job(s) per device": m.loc[w, row] for w in setup.WORKLOADS}}
                         for o, pair in TABLE.items() for n, row in zip(("one", "several"), pair) if row])


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("results", type=Path)
    a.add_argument("out", type=Path)
    args = a.parse_args()
    reads = Reads(setup.HERE)
    batches, jobs, _ = write.read(args.results.resolve())
    check_observations(batches, setup.all_batches(), setup.ROWS, str(args.results))
    jobs, extra = jobs.rename(columns=NAMES), write.read_extra(args.results.resolve()).rename(columns=NAMES)
    losses = summary.losses(jobs, list(setup.ROWS))
    conclusion = claims.several_calls(losses.reset_index())
    write_files(args.out, {"summary.txt": "\n".join(summary.text(losses, jobs, extra, "stored")) + "\n",
                           "table.csv": table(losses).to_csv(index=False, float_format="%.17g"),
                           "conclusion.txt": report.text([conclusion])}, reads.record())


if __name__ == "__main__":
    main()
