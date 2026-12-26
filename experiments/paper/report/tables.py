"""The paper's 19 result tables from the results of the experiments, each as the paper's LaTeX (<name>.tex) and as text (<name>.txt).
Losses are batch losses, %, except the energy examples (jobs) and the maximum regret (the largest gap to the best reachable one).

    python -m experiments.paper.report.tables results/paper_quick

writes results/paper_quick/paper/tables; with --out FOLDER, FOLDER/tables. Beside the tables, with every digit: bootstrap_groups.csv (the
intervals), energy_examples.csv, late_decisions.csv, device_check.csv and device_check_tests.csv."""
from collections.abc import Callable

import pandas as pd

from experiments.paper.report import sources
from experiments.paper.report.write import csv
from qubo_portfolio import paths
from qubo_portfolio.data import datasets
from qubo_portfolio.data.tables import read_exact
from qubo_portfolio.evaluation import double_load
from qubo_portfolio.evaluation.experiment.inputs import StoredRun
from qubo_portfolio.evaluation.experiment.provenance import Reads, write_files
from qubo_portfolio.evaluation.paper import (comparison_tables, decision_times, device_check, energy_examples, inputs, instance_table, maximum_regret,
                                             reachable, study_tables, tie_order)
from qubo_portfolio.evaluation.paper.readable import as_text
from qubo_portfolio.fitting.selection import select

TIES = "Of equally bad jobs, water-filling's worst is the first in the order of the paper's files. That order is from the paper's stored study."


def from_results(x: inputs.Inputs) -> dict[str, Callable[[], str]]:
    """The tables that need nothing but the results: how to make each, as LaTeX."""
    T = x.losses
    return {
        "load_rows": lambda: comparison_tables.load(double_load.load_table(T.loc[:, list(double_load.MAIN_TABLE)], x.double["test"])),
        "policies_rows": lambda: comparison_tables.policies(T),
        "contrasts_rows": lambda: comparison_tables.contrasts(T, x.families),
        "layouts_rows": lambda: comparison_tables.layouts(T),
        "layouts_ci_rows": lambda: comparison_tables.layout_differences(T),
        "distribution_rows": lambda: comparison_tables.distribution(T),
        "joint_rows": lambda: comparison_tables.one_call(T, x.families),
        "start_rows": lambda: comparison_tables.starts(T),
        "selection_ranks": lambda: comparison_tables.selection(select(x.validation_batches).ranks),
        "live": lambda: study_tables.live_table(x.live),
        "objectives": lambda: study_tables.objectives(x.objectives),
        "more_jobs": lambda: study_tables.more_jobs(x.double)}


def with_measurements(x: inputs.Inputs, run: StoredRun, workers: int) -> tuple[dict[str, str], dict[str, pd.DataFrame]]:
    """(the other tables but one as LaTeX, the values behind them)."""
    overhead, features = (read_exact(paths.RUN / f) for f in ("overhead_plan.csv", "batch_features.csv"))
    measured, examples, (summary, tests) = sources.decisions(), sources.energies(run), sources.device_checks()
    regrets = sources.maximum_regrets(x, reachable.reachable(run, workers))
    splits = {s: datasets.split("paper", s) for s in ("train", "validation", "test")}
    tables = {"main_rows": comparison_tables.main(x.losses, comparison_tables.decision_ranges(overhead, features, x.picks)),
              "regret_rows": maximum_regret.table(regrets), "decision_final": decision_times.table(measured), "energy_examples": energy_examples.table(examples),
              "instances": instance_table.table(splits, sources.metadata("mqlib"), sources.metadata("generated")), "device_check": device_check.table(summary)}
    return tables, {"energy_examples": examples.reset_index(), "late_decisions": sources.late_decisions(run, x.calls, measured),
                    "device_check": summary.rename_axis(["algorithm", "run"]).reset_index(), "device_check_tests": tests.reset_index()}


def main() -> None:
    args = sources.arguments(__doc__)
    reads = Reads(sources.HERE)
    x, run = inputs.read(args.results), sources.test_run(sources.models(args.results))
    tables, values = with_measurements(x, run, args.workers)
    tables |= {name: write() for name, write in from_results(x).items()}
    values["bootstrap_groups"] = study_tables.group_intervals(x.losses, tie_order.paper_order(x.jobs, sources.FROM_THE_PAPER["tie order"]))
    tables["bootstrap_groups"] = study_tables.bootstrap_groups(values["bootstrap_groups"])
    notes = {"bootstrap_groups": [TIES, *study_tables.rounded_twice(values["bootstrap_groups"])]}
    files = {f"{name}.csv": csv(t) for name, t in values.items()}
    for name, latex in tables.items():
        files[f"{name}.tex"] = "".join(f"% {n}\n" for n in notes.get(name, [])) + latex
        files[f"{name}.txt"] = as_text(latex) + "".join(f"\n{n}" for n in notes.get(name, [])) + "\n" * (name in notes)
    write_files(args.out / "tables", files, reads.record())
    print(f"{len(tables)} tables in {args.out / 'tables'}")


if __name__ == "__main__":
    main()
