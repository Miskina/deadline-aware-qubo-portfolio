"""The paper's six figures with data (1, 2, 8, 9, 10, 11): the series as CSV and the drawing as PDF, both under the figure's name in the paper.

    python -m experiments.paper.report.figures results/paper_quick

writes results/paper_quick/paper/figures; with --out FOLDER, FOLDER/figures. Figures 3 to 7 show no measured data.

batch_plan          Figure 1: a batch of the test split and its plan
profile_vs_trace    Figure 2: job loss along one long call and of calls planned for N iterations
policy_effects      Figure 8: reductions in mean batch loss
dispersion_paired   Figure 9: how often a batch's loss changes by more than a threshold
call_allocation     Figure 10: calls per job of the chosen policy
solver_measured     Figure 11: the algorithms that win with a single call (job loss)"""
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from experiments.paper.report import sources
from qubo_portfolio import gap, paths
from qubo_portfolio.data import profiles
from qubo_portfolio.evaluation.experiment.inputs import StoredRun, references
from qubo_portfolio.evaluation.experiment.provenance import Reads, write_manifest
from qubo_portfolio.evaluation.paper import change_figures, drawing, figures, inputs, reachable
from qubo_portfolio.evaluation.paper.style import DEADLINES
from qubo_portfolio.scheduling.problem import RANK

FORMATS = {   # the digits of the paper's data set; the deadline in seconds
    "start_ms": ".17g", "end_ms": ".17g", "trace_loss_pct": ".10g", "profile_loss_pct": ".10g", "deadline_s": "g", "reduction_mean_pp": ".6f", "interval_low_pp": ".6f",
    "interval_high_pp": ".6f", "change_threshold_pp": ".8g", "share_of_batches_percent": ".8g", "share_percent": ".4f"}


def csv(t: pd.DataFrame) -> str:
    return t.assign(**{c: t[c].map(lambda v, f=f: "" if np.isnan(v) else format(v, f)) for c, f in FORMATS.items() if c in t}).to_csv(index=False)


def trace_and_profile() -> pd.DataFrame:
    (pool, name), parts = figures.TRACE_INSTANCE, []
    best_and_random = gap.best_value(pool, name), gap.random_value(pool, name)
    for algorithm, folder in figures.TRACE_ALGORITHMS.items():
        trace = np.load(paths.FIGURE_TRACES / folder / f"{name}.npy", mmap_mode="r")
        a, b = figures.trace_and_profile(trace, profiles.load(pool, folder, name, lowest=RANK), gap.bound(pool, name), best_and_random)
        parts.append(pd.DataFrame({"algorithm": algorithm, "N": np.arange(1, len(a) + 1), "trace_loss_pct": a, "profile_loss_pct": b}))
    return pd.concat(parts, ignore_index=True)


def drawn(x: inputs.Inputs, run: StoredRun, workers: int) -> dict[str, tuple[pd.DataFrame, Figure, Mapping[str, Any]]]:
    """{name: (series, drawing, its look)}."""
    jobs, _, bars = sources.figure_1(run, x.calls)
    trace, effects, changes = trace_and_profile(), change_figures.policy_effects(x.losses, x.families), change_figures.paired_changes(x.losses)
    calls = figures.call_allocation(figures.calls_per_job(sources.with_planned_times(run, x.calls), sources.pools()), DEADLINES)
    winners = reachable.winners(reachable.reachable(run, workers), run.pool, references(run.pool, workers))
    serif, plain = drawing.COMPUTER_MODERN, drawing.PLAIN
    return {"batch_plan": (figures.bars_table(bars, jobs), drawing.plan(bars, jobs, figures.PLAN_BATCH[1]), serif),
            "profile_vs_trace": (trace, drawing.trace_and_profile(trace), serif), "policy_effects": (effects, drawing.policy_effects(effects), plain),
            "dispersion_paired": (changes, drawing.paired_changes(changes), plain), "call_allocation": (calls, drawing.shares(calls, drawing.CALLS), plain),
            "solver_measured": (winners, drawing.shares(winners, drawing.WINNERS), plain)}


def main() -> None:
    args = sources.arguments(__doc__)
    reads, folder = Reads(sources.HERE), args.out / "figures"
    all_figures = drawn(inputs.read(args.results), sources.test_run(sources.models(args.results)), args.workers)
    folder.mkdir(parents=True)
    for name, (series, figure, look) in all_figures.items():
        (folder / f"{name}.csv").write_text(csv(series))
        drawing.save(figure, folder / f"{name}.pdf", look)
    write_manifest(folder, reads.record())
    print(f"{len(all_figures)} figures in {folder}")


if __name__ == "__main__":
    main()
