"""The 117 numbers printed in the paper's text, each made from the results of the experiments and compared with the printed one.

    python -m experiments.paper.report.numbers results/paper_quick

writes numbers.txt, numbers.csv (the same as a table) and numbers.manifest.json into results/paper_quick/paper, or into the folder of --out.
A number that was not made here but read from a result of the paper has a source that starts "from the paper's stored study"."""
from experiments.paper.report import sources, write
from qubo_portfolio import paths
from qubo_portfolio.data.tables import read_exact
from qubo_portfolio.evaluation import double_load
from qubo_portfolio.evaluation.experiment.inputs import references
from qubo_portfolio.evaluation.experiment.provenance import Reads
from qubo_portfolio.evaluation.export import METHODS
from qubo_portfolio.evaluation.paper import inputs, measured_numbers, reachable, setup_numbers, simulated_numbers
from qubo_portfolio.evaluation.paper.numbers import Number, listed, rows
from qubo_portfolio.evaluation.paper.style import CHOSEN


def numbers(x: inputs.Inputs, models: sources.Models, workers: int) -> list[Number]:
    run, pools, stored = sources.test_run(models), sources.pools(), sources.FROM_THE_PAPER
    setup, best, measured, (summary, tests) = sources.setup(x, models), reachable.reachable(run, workers), sources.decisions(), sources.device_checks()
    timed = double_load.decision_ms(read_exact(paths.DOUBLE_LOAD / "decision_time/charge.csv"))
    validation = references({n: pools[n] for n in (paths.RUN / "validation/instances.txt").read_text().split()}, workers)
    return [
        *setup_numbers.numbers(setup),
        *simulated_numbers.numbers(x, sources.with_planned_times(run, x.calls), sources.maximum_regrets(x, best), pools, timed,
                                   tuple(setup.single["test"][k] for k in double_load.LAYOUTS)),
        *simulated_numbers.single_call_numbers(reachable.winners(best, run.pool, references(run.pool, workers))),
        *simulated_numbers.modos_numbers(read_exact(stored["readings of Módos et al."]), validation),
        *measured_numbers.live_numbers(measured_numbers.with_decisions(x.live), float(run.F[run.position[sources.LOST[0]], run.configurations.index(sources.LOST[1])])),
        *measured_numbers.decision_numbers(measured, sources.late_decisions(run, x.calls, measured), sources.figure_1(run, x.calls)[1]),
        *measured_numbers.device_numbers(summary, tests, read_exact(stored["device shifts"])),
        *measured_numbers.reuse_numbers(read_exact(stored["reuse of draws"]), len(x.losses)),
        *measured_numbers.energy_numbers(sources.energies(run)),
        *measured_numbers.oracle_numbers(x.oracle),
        *measured_numbers.family_numbers(x.jobs.loc[x.jobs.policy == METHODS[CHOSEN].id])]


def main() -> None:
    args = sources.arguments(__doc__)
    reads = Reads(sources.HERE)
    found = numbers(inputs.read(args.results), sources.models(args.results), args.workers)
    write.in_report(args.out, "numbers", {"numbers.txt": listed(found), "numbers.csv": write.csv(rows(found))}, reads.record())
    print(listed(found).splitlines()[0])


if __name__ == "__main__":
    main()
