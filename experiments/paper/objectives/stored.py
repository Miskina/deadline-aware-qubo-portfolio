"""The study's stored results (made with the paper's original code) in the common tables; nothing is planned. `paper_check` compares
the new results with them.

    python -m experiments.paper.objectives.stored results/stored/objectives/validation"""
import argparse
from pathlib import Path

from experiments.paper.objectives import setup
from qubo_portfolio import paths
from qubo_portfolio.data import datasets
from qubo_portfolio.data.tables import read_exact
from qubo_portfolio.evaluation.experiment import inputs, play
from qubo_portfolio.evaluation.experiment.provenance import Reads, shown
from qubo_portfolio.evaluation.results import run as stored_run
from qubo_portfolio.evaluation.results import write
from qubo_portfolio.evaluation.results.tables import RESULT, Manifest
from qubo_portfolio.evaluation.results.validation import check_observations

FOLDER = paths.STUDIES / "objectives/validation"
NAMES = {"row": "policy", "factor": "workload", "budget_ms": "deadline_ms", "calls": "planned_calls", "plan_budget_ms": "planning_ms"}


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("out", type=Path)
    a.add_argument("--workers", type=int, default=4)
    args = a.parse_args()
    reads = Reads(setup.HERE)
    key = dict(study=setup.STUDY, protocol="simulated", split=setup.SPLIT, run="stored")
    jobs, plans = (read_exact(FOLDER / f).rename(columns=NAMES).assign(**key) for f in ("jobs.csv.gz", "plans.csv.gz"))
    jobs["position"] = jobs.groupby(RESULT, sort=False).cumcount()   # the file's order is the batch's (checked below)
    pools = {n: datasets.instances()[n]["pool"] for n in dict.fromkeys(jobs.instance)}
    b, j = play.scored(jobs, plans, stored_run.families(), inputs.references(pools, args.workers), shown(FOLDER))
    check_observations(b, setup.all_batches(), setup.ROWS, "the stored objectives study")
    extra = plans.loc[:, [*RESULT, *(c for c in plans if c not in RESULT and c != "planning_ms")]]
    made = reads.record()
    write.write(args.out, b, j, Manifest("stored", setup.STUDY, "simulated", made["inputs"], {}, ["loss", "family", "pool"], list(setup.ROWS), len(b) // len(setup.ROWS), {},
                                         "the results stored with the paper; the losses computed here", made=made), extra)


if __name__ == "__main__":
    main()
