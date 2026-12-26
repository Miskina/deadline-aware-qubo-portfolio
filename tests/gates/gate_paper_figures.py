"""Gate of a report's figures: the series behind them against the paper's, exact, line by line as text. The drawings are not compared; each
must be there.

    .venv/bin/python tests/gates/gate_paper_figures.py results/paper_quick/paper

Figure 1            the batch and its plan: decision time, sizes, and every call's planned start and end (figures_numbers.txt)
Figures 2, 8 to 11  every line of the paper's CSV
Figures 3 to 7 show no measured data."""
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from paper_inputs import Tally, report_folder  # noqa: E402

from qubo_portfolio import paths  # noqa: E402
from qubo_portfolio.data import datasets  # noqa: E402

SERIES = {"profile_vs_trace": "Figure_02_profile_trace", "policy_effects": "Figure_08_policy_effects", "dispersion_paired": "Figure_09_paired_changes",
          "call_allocation": "Figure_10_call_allocation", "solver_measured": "Figure_11_single_call_winners"}
DEADLINE_MS = 1000   # Figure 1's


def figure_1(file, tally):
    records = (paths.PAPER_FIGURES / "figures_numbers.txt").read_text().splitlines()[1:]
    of = {k.strip(): v.split("  #")[0].strip() for k, _, v in (x.partition("=") for x in records)}
    calls = common.read_csv(file)
    decision = calls.start_ms.min()
    tally.check("Figure 1: decision time and time to plan with, ms", [f"{decision:.1f}", f"{DEADLINE_MS - decision:.1f}"], [of["fig2.D_hat_ms"], of["fig2.B_prime_ms"]])
    n = {name: r["n"] for name, r in datasets.instances().items()}
    for k, name in sorted(set(zip(calls.job, calls.instance))):
        theirs, size = re.findall(r"^(\w+) \(.*?n = (\d+)\)", of[f"fig2.job{k}"])[0]
        tally.check("Figure 1: jobs and their sizes", (name, n[name]), (theirs, int(size)), f"job {k}")
    ours = [f"job {k} {c} N = {N}: planned {a:.1f} -> {b:.1f} ms" for k, c, N, a, b in zip(calls.job, calls.configuration, calls.iterations, calls.start_ms, calls.end_ms)]
    tally.lines("Figure 1: calls with planned start and end", sorted(ours), sorted(v.split(" (copy")[0] for k, v in of.items() if k.startswith("fig2.call.")))


def main():
    tally = Tally()
    folder = report_folder(__doc__, "figures", tally) / "figures"
    figure_1(folder / "batch_plan.csv", tally)
    for name, theirs in SERIES.items():
        tally.lines(f"{name}.csv, lines of {theirs}.csv", (folder / f"{name}.csv").read_text().splitlines(), (paths.PAPER_FIGURES / f"{theirs}.csv").read_text().splitlines())
    for name in ("batch_plan", *SERIES):
        tally.check("drawings", (folder / f"{name}.pdf").read_bytes()[:5], b"%PDF-", name)
    return not tally.close("PAPER FIGURES")


if __name__ == "__main__":
    sys.exit(main())
