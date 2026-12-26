"""The study's stored results (made with the paper's original code) in the common tables; nothing is planned. Stored are the jobs' values and
numbers of calls, not the plans.

    python -m experiments.paper.double_load.stored results/stored/double_load/validation"""
import argparse
from pathlib import Path

from experiments.paper.double_load import setup
from qubo_portfolio import paths
from qubo_portfolio.data import datasets
from qubo_portfolio.data.tables import read_exact
from qubo_portfolio.evaluation import double_load
from qubo_portfolio.evaluation.experiment import inputs, play
from qubo_portfolio.evaluation.experiment.provenance import Reads, shown
from qubo_portfolio.evaluation.export import METHODS
from qubo_portfolio.evaluation.results import run as stored_run
from qubo_portfolio.evaluation.results import write
from qubo_portfolio.evaluation.results.tables import RESULT, Manifest
from qubo_portfolio.evaluation.results.validation import check_observations


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("out", type=Path)
    a.add_argument("--workers", type=int, default=4)
    args = a.parse_args()
    out = args.out.resolve()
    reads, split, folder = Reads(*setup.CODE), out.name, paths.DOUBLE_LOAD / out.name
    names = {double_load.NAMES[m]: METHODS[m].id for m in setup.ROWS}
    jobs = read_exact(folder / "jobs.csv.gz").rename(columns={"budget_ms": "deadline_ms", "calls": "planned_calls"})
    jobs = jobs.assign(policy=jobs.row.map(names), study=setup.STUDY, protocol="simulated", split=split, run="stored", workload=double_load.FACTOR).drop(columns=["row", "loss"])
    jobs["position"] = jobs.groupby(RESULT, sort=False).cumcount()   # the file's order is the batch's (checked below)
    pools = {n: datasets.instances()[n]["pool"] for n in dict.fromkeys(jobs.instance)}
    nothing = jobs[RESULT].drop_duplicates().assign(planning_ms=float("nan"))
    b, j = play.scored(jobs, nothing, stored_run.families(), inputs.references(pools, args.workers), shown(folder))
    check_observations(b, setup.all_batches(split), list(names.values()), "the stored study")
    made = reads.record()
    write.write(out, b, j, Manifest("stored", setup.STUDY, "simulated", made["inputs"], {}, ["loss", "family", "pool"], list(names.values()), len(b) // len(names), {},
                                    "the results stored with the paper; the losses computed here", made=made))


if __name__ == "__main__":
    main()
