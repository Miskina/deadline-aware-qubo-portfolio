"""The study's tables and conclusion from its results, stored or new, and the main comparison's at one job per device.

    python -m experiments.paper.double_load.report results/paper_quick/double_load/validation results/paper_quick/double_load/test \
        results/paper_quick/main/test results/paper_quick/double_load/report

summary_<split>.txt   the six methods: mean losses, paired differences with the paper's intervals, jobs with several calls or none
load.csv              the paper's table of one and two jobs per device (test)
conclusion.txt        whether the advantage over the static portfolio grows with more jobs than devices"""
import argparse
from pathlib import Path

import pandas as pd

from experiments.paper.double_load import setup
from qubo_portfolio.data import batches as batch_lists
from qubo_portfolio.data import portfolio
from qubo_portfolio.data.tables import read_exact
from qubo_portfolio.evaluation import double_load
from qubo_portfolio.evaluation.conclusions import claims, report
from qubo_portfolio.evaluation.experiment.provenance import Reads, write_files
from qubo_portfolio.evaluation.export import METHOD_OF, METHODS, SPLIT_TAG
from qubo_portfolio.evaluation.results import write
from qubo_portfolio.evaluation.results.validation import check_observations
from qubo_portfolio.evaluation.statistics.bootstrap_as_run import more_jobs_generator


def job_rows(folder: Path, split: str) -> pd.DataFrame:
    """(method, layout, deadline_ms, batch, loss, calls), of a folder that holds every method on every batch of the split."""
    batches, jobs, _ = write.read(folder.resolve())
    check_observations(batches, setup.all_batches(split), [METHODS[m].id for m in setup.ROWS], str(folder))
    return jobs.assign(method=jobs.policy.map(METHOD_OF), calls=jobs.planned_calls.astype(int))


def one_per_device(folder: Path) -> pd.DataFrame:
    """(layout, deadline_ms, batch) x method, the main comparison's batch losses."""
    b = write.read(folder.resolve())[0]
    return b.assign(method=b.policy.map(METHOD_OF)).set_index(["layout", "deadline_ms", "batch", "method"]).loss.unstack("method")


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("validation", "test", "main_test", "out"):
        a.add_argument(x, type=Path)
    args = a.parse_args()
    reads, files = Reads(*setup.CODE), {}
    decision, jobs = double_load.decision_ms(read_exact(setup.CHARGE)), {s: job_rows(getattr(args, s), s) for s in setup.SPLITS}
    for split, j in jobs.items():
        sizes = [len(batch_lists.stored("batches", split, len(portfolio.layouts()[x]))) for x in setup.LAYOUTS]
        files[f"summary_{split}.txt"] = double_load.text(j, decision, SPLIT_TAG[split], more_jobs_generator(sizes)) + "\n"
    single, double = one_per_device(args.main_test), double_load.losses(jobs["test"])
    table = double_load.load_table(single, double)
    files["load.csv"] = table.set_axis([f"{m}, {w}" for m, w in table.columns], axis=1).to_csv(float_format="%.17g")
    files["conclusion.txt"] = report.text([claims.more_jobs(single, double)])
    write_files(args.out, files, reads.record())


if __name__ == "__main__":
    main()
