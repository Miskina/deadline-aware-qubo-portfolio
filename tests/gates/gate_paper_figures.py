"""Gate of the data behind the paper's figures (design note 26), exact, line by line as text.

    .venv/bin/python tests/gates/gate_paper_figures.py [--draw FOLDER]

Figure 1   the batch and its plan: decision time, sizes, and every call's planned start and end (figures_numbers.txt)
Figure 2   the job loss along two long calls (from their stored traces) and at calls of their own (from the profiles)
Figure 10  calls per job of the chosen policy
Figures 8, 9 and 11 are in gate_evaluation and gate_reference. Figures 3 to 7 show no measured data."""
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from paper_inputs import Tally, pools  # noqa: E402

from qubo_portfolio import gap, paths  # noqa: E402
from qubo_portfolio.data import datasets, profiles  # noqa: E402
from qubo_portfolio.evaluation.paper import drawing, figures  # noqa: E402
from qubo_portfolio.evaluation.paper.style import CHOSEN, DEADLINES  # noqa: E402
from qubo_portfolio.evaluation.results.methods import read_calls  # noqa: E402
from qubo_portfolio.scheduling.problem import RANK, Call, plan_of  # noqa: E402


def figure_1(calls):
    """(the planner's batch, the bars) of Figure 1."""
    layout, B, b = figures.PLAN_BATCH
    run = common.Run("test")
    batch = run.batch(layout, B, b, run.planning_ms(B, "et_q_plain", "cp_Et", layout, b))
    rows = calls.loc[(calls.layout == layout) & (calls.deadline_ms == B) & (calls.batch == b)]
    lists = {j: [Call(int(d), c, int(N)) for d, c, N in zip(g.device, g.configuration, g.N)] for j, g in rows.groupby("instance")}
    return batch, figures.plan_bars(plan_of(lists), batch)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--draw", type=Path, help="also draw Figures 1, 2, 8, 9, 10 and 11 into this folder")
    args = a.parse_args()
    t0, tally = time.perf_counter(), Tally()
    calls = read_calls("test")
    calls = calls.loc[calls.method == CHOSEN]
    of = {k.strip(): v.split("  #")[0].strip() for k, _, v in (x.partition("=") for x in (paths.PAPER_FIGURES / "figures_numbers.txt").read_text().splitlines()[1:])}

    batch, bars = figure_1(calls)
    tally.check("Figure 1: decision time and time to plan with, ms", [f"{batch.decision_ms:.1f}", f"{batch.planning_ms:.1f}"], [of["fig2.D_hat_ms"], of["fig2.B_prime_ms"]])
    n = {name: r["n"] for name, r in datasets.instances().items()}
    for k, job in enumerate(batch.jobs, 1):
        name, size = re.findall(r"^(\w+) \(.*?n = (\d+)\)", of[f"fig2.job{k}"])[0]
        tally.check("Figure 1: jobs and their sizes", (job, n[job]), (name, int(size)), f"job {k}")
    stored = [v for k, v in of.items() if k.startswith("fig2.call.")]
    drawn = [f"job {batch.jobs.index(b.job) + 1} {b.call.configuration} N = {b.call.N}: planned {b.start_ms:.1f} -> {b.end_ms:.1f} ms" for b in bars]
    tally.lines("Figure 1: calls with planned start and end", sorted(drawn), sorted(v.split(" (copy")[0] for v in stored))

    pool, name = figures.TRACE_INSTANCE
    references, lines = (gap.best_value(pool, name), gap.random_value(pool, name)), ["algorithm,N,trace_loss_pct,profile_loss_pct"]
    for algorithm, folder in figures.TRACE_ALGORITHMS.items():
        trace = np.load(paths.FIGURE_TRACES / folder / f"{name}.npy", mmap_mode="r")
        lines += figures.trace_lines(algorithm, *figures.trace_and_profile(trace, profiles.load(pool, folder, name, lowest=RANK), gap.bound(pool, name), references))
    tally.lines("Figure 2: lines of Figure_02_profile_trace.csv", lines, (paths.PAPER_FIGURES / "Figure_02_profile_trace.csv").read_text().splitlines())

    counts = figures.call_allocation(figures.calls_per_job(calls, pools()), DEADLINES)
    lines = counts.assign(deadline_s=counts.deadline_s.map("{:g}".format), share_percent=counts.share_percent.map("{:.4f}".format)).to_csv(index=False).splitlines()
    tally.lines("Figure 10: lines of Figure_10_call_allocation.csv", lines, (paths.PAPER_FIGURES / "Figure_10_call_allocation.csv").read_text().splitlines())
    ok = tally.close("PAPER FIGURES")
    if args.draw:
        args.draw.mkdir(parents=True, exist_ok=True)
        drawing.plan(bars, batch.deadline_ms).savefig(args.draw / "Figure_01_plan.pdf")
        drawing.write(args.draw)
    print(f"{time.perf_counter() - t0:.0f} s")
    return not ok


if __name__ == "__main__":
    sys.exit(main())
