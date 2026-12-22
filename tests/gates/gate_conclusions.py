"""Gate: the paper's conclusions on the stored results (design note 28). Every method must have been run on
exactly the batches of datasets/ (design note 30), every statement of the paper must hold, and the verdict of every
hypothesis at every deadline must be the one in conclusions_expected.txt. The log holds the tables and all the numbers.

    .venv/bin/python tests/gates/gate_conclusions.py"""
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import paper_inputs
import pandas as pd

from qubo_portfolio import paths
from qubo_portfolio.data.tables import read_exact
from qubo_portfolio.evaluation.conclusions import claims, report
from qubo_portfolio.evaluation.export import MAIN_TABLE, METHOD_OF, METHODS
from qubo_portfolio.evaluation.paper.inputs import Inputs
from qubo_portfolio.evaluation.results.run import read_live
from qubo_portfolio.evaluation.results.validation import LAYOUTS, THREE, check_observations, members, planned
from qubo_portfolio.fitting.selection import select

EXPECTED = Path(__file__).with_name("conclusions_expected.txt")
OBJECTIVE_ROWS = ("1 E[max] several", "2 E[max] one", "3 A several plain", "4 A several", "5 A one", "6 B several", "7 B one", "4f A several, search free", "6f B several, search free")


LIVE = {"live_2026-12-17": "loss_live", "live_2026-12-17_simulated": "loss_sim"}


def live(split: str) -> pd.DataFrame:
    """The on-clock runs of 17 December, live and simulated."""
    b, _, _ = read_live(split)
    check_observations(b, planned("live", split, 1, THREE), LIVE, f"live runs, {split}", policy="run")
    wide = b.pivot(index=["layout", "deadline_ms", "batch"], columns="run", values="loss").sort_index()
    return pd.DataFrame({name: wide[run] for run, name in LIVE.items()})


def objectives() -> pd.DataFrame:
    """The study's stored batch losses, every variant on exactly its batches."""
    folder, cell = paths.STUDIES / "objectives/validation", ["factor", "layout", "budget_ms", "batch"]
    losses, jobs = read_exact(folder / "batches.csv"), read_exact(folder / "jobs.csv.gz")
    rows = losses.melt(cell, var_name="row", value_name="loss").merge(members(jobs, ["row", *cell]).reset_index(), on=["row", *cell], how="outer")
    check_observations(rows.rename(columns={"factor": "workload", "budget_ms": "deadline_ms"}),
                       {**planned("batches", "validation", 1, THREE), **planned("double_batches", "validation", 2, THREE)}, OBJECTIVE_ROWS, "objectives study", policy="row")
    return losses


def simulated() -> Inputs:
    """The main comparison and the study with two jobs per device, every method on exactly its batches."""
    x = paper_inputs.simulated()
    for split, rows in (("validation", x.validation_batches), ("test", x.batches)):
        check_observations(rows, planned("batches", split, 1, LAYOUTS), [p.id for p in METHODS.values()], f"main comparison, {split}")
        check_observations(x.double_batches[split], planned("double_batches", split, 2, THREE), MAIN_TABLE, f"two jobs per device, {split}", policy="method")
    return x


def conclusions() -> list[claims.Conclusion]:
    x, study = simulated(), objectives()
    parts = [partial(claims.joint_planning, x.losses, x.families, METHOD_OF[select(x.validation_batches).chosen]),
             partial(claims.several_calls, study), partial(claims.local_search, x.losses, x.families),
             partial(claims.initial_plan, x.losses, x.families),
             partial(claims.more_jobs, x.losses, x.double["test"]), partial(claims.live_agreement, {s: live(s) for s in ("validation", "test")})]
    with ProcessPoolExecutor(len(parts), multiprocessing.get_context("fork")) as pool:
        return [f.result() for f in [pool.submit(p) for p in parts]]


def main() -> bool:
    found = conclusions()
    print(report.text(found))
    broken = [s.text for c in found for s in c.statements if not s.holds]
    ours, expected = report.summary(found).splitlines(), EXPECTED.read_text().splitlines()
    differ = [(a, b) for a, b in zip(ours, expected) if a != b]
    for s in broken:
        print(f"  a statement of the paper does not hold: {s}")
    for a, b in differ:
        print(f"  found    {a}\n  expected {b}")
    ok = not broken and ours == expected
    print(f"  {len(ours)} lines of the summary, {len(expected)} expected, {len(differ)} differ\nGATE CONCLUSIONS {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    sys.exit(not main())
