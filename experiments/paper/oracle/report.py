"""The best possible plan against the methods, from its results, stored or new, and the main comparison's.

    python -m experiments.paper.oracle.report results/paper_quick/oracle/test results/paper_quick/main/test results/paper_quick/oracle/report

summary.txt   the mean losses of the best plan and of five methods, and whether any method is below the bound (it cannot be)
means.csv     mean batch loss of the best plan and of all 29 methods per deadline, every layout weighted the same"""
import argparse
from pathlib import Path

import pandas as pd

from experiments.paper.oracle import setup
from qubo_portfolio.evaluation import oracle
from qubo_portfolio.evaluation.experiment.provenance import Reads, write_files
from qubo_portfolio.evaluation.export import METHOD_OF, METHODS, run_policy
from qubo_portfolio.evaluation.results import write
from qubo_portfolio.evaluation.results.tables import RESULT
from qubo_portfolio.evaluation.results.validation import check_observations

COMPARED = [("best_single", "minmax_wf"), ("et_q_plain", "cp_Et"), ("et_q_plain", "minmax_wf"), ("knn_euclid", "cp_Et"), ("knn_euclid", "minmax_wf")]   # the run's names
CELL = ["layout", "deadline_ms"]


def pooled(x: pd.DataFrame, by: list[str]) -> pd.Series:
    return x.groupby([*by, *CELL]).loss.mean().groupby([*by, "deadline_ms"]).mean()


def summary(best: pd.DataFrame, methods: pd.DataFrame) -> str:
    """In the form in which the paper's study printed it."""
    x = pd.concat([methods.loc[methods.policy == run_policy(m, p).id].assign(model=m, run_policy=p) for m, p in COMPARED])
    x = x.merge(best[[*CELL, "batch", "bound"]], on=[*CELL, "batch"], validate="many_to_one")
    below = int(oracle.below_bound(x.loss, x.bound).sum())
    table = pooled(x, ["model", "run_policy"]).unstack("deadline_ms").rename_axis(columns="budget_ms", index=["model", "policy"])
    line = pooled(best, []).round(4).rename_axis("budget_ms").to_string().replace("\n", " | ")
    return "\n".join([f"{len(best)} batches (test); stopped by the {oracle.LIMIT_S:.0f} s limit: {int(best.stopped.sum())}; largest loss - bound "
                      f"{float((best.solver_loss - best.bound).max()):.2e}; jobs without a call {int(best.no_call.sum())}; calls per batch {best.calls.mean():.2f}",
                      f'CHECK no stored policy beats the bound: {"FAIL" if below else "PASS"} ({len(x)} policy batches, {below} below)',
                      "mean loss (%), mean of the layouts' means", "oracle, every N".ljust(34) + line, table.round(4).to_string()]) + "\n"


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("results", "main_test", "out"):
        a.add_argument(x, type=Path)
    args = a.parse_args()
    reads = Reads(setup.HERE)
    b, jobs, _ = write.read(args.results.resolve())
    check_observations(b, setup.all_batches(), [setup.POLICY], str(args.results))
    best = b.merge(write.read_extra(args.results.resolve()), on=RESULT, validate="one_to_one")
    best = best.merge(jobs.assign(no_call=jobs.planned_calls == 0).groupby(RESULT).no_call.sum().reset_index(), on=RESULT, validate="one_to_one")
    methods = write.read(args.main_test.resolve())[0]
    check_observations(methods, setup.all_batches(), [p.id for p in METHODS.values()], str(args.main_test))
    bound = methods.merge(best[[*CELL, "batch", "bound"]], on=[*CELL, "batch"], validate="many_to_one")
    if bool(oracle.below_bound(bound.loss, bound.bound).any()):
        raise SystemExit("a method is below the bound of the best possible plan: one of the two is wrong")
    means = pd.concat([pooled(best, []).rename("oracle").to_frame().T, pooled(methods, ["policy"]).unstack("deadline_ms").rename(index=METHOD_OF).reindex(list(METHODS))])
    write_files(args.out, {"summary.txt": summary(best, methods), "means.csv": means.rename_axis("method").to_csv(float_format="%.17g")}, reads.record())


if __name__ == "__main__":
    main()
