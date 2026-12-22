"""The study's printed summary from its three tables (in the stored files' column names; without the search times where they were not kept): W batch losses (factor, layout, budget_ms, batch) x row,
J jobs, Q plans. The bootstrap uses the study's draws: one generator, workload after workload, pair after pair, deadline after deadline."""
from typing import Any, cast

import numpy as np
import pandas as pd

from experiments.paper.objectives.setup import PAIRS
from qubo_portfolio.evaluation.statistics.bootstrap_as_run import sequential_intervals

ROUNDS = 2000


def losses(J: pd.DataFrame, rows: list[str]) -> pd.DataFrame:
    return J.groupby(["row", "factor", "layout", "budget_ms", "batch"]).loss.max().unstack("row")[rows]


def differences(x: pd.DataFrame, rng: np.random.Generator) -> list[str]:
    """One line per pair of rows: the mean difference per deadline (layouts weigh the same) and its 95 % interval over batches."""
    pairs = [p for p in PAIRS if p[1] in x and p[2] in x]
    cells = [(cast(int, B), [(z[r] - z[s]).to_numpy() for _, z in y.groupby("layout")]) for _, r, s in pairs for B, y in x.groupby("budget_ms")]
    intervals = sequential_intervals([d for _, d in cells], rng, ROUNDS)
    text = [f"{B / 1000:g} s {np.mean([e.mean() for e in d]):+.4f} [{lo:+.4f}, {hi:+.4f}]" for (B, d), (lo, hi) in zip(cells, intervals)]
    n = len(text) // len(pairs)
    return [f"  {what} ({r} - {s}): " + "; ".join(text[k * n:(k + 1) * n]) + f"; batches lower {100 * (x[r] < x[s]).mean():.0f}%, "
            f"equal {100 * (x[r] == x[s]).mean():.0f}%, higher {100 * (x[r] > x[s]).mean():.0f}%" for k, (what, r, s) in enumerate(pairs)]


def text(W: pd.DataFrame, J: pd.DataFrame, Q: pd.DataFrame, charge: str) -> list[str]:
    """The lines after the check of row 1, without the last (the run's seconds)."""
    rng, rows = np.random.default_rng(0), list(W.columns)
    out: list[str] = []
    deadlines = W.index.get_level_values("budget_ms").nunique()
    groups: Any = W.groupby(level="factor")
    for f, x in groups:
        n = x.groupby("layout").size().floordiv(deadlines).to_dict()
        mean = x.groupby(["layout", "budget_ms"]).mean().groupby("budget_ms").mean()
        sd = ((x ** 2).groupby(["layout", "budget_ms"]).mean().groupby("budget_ms").mean() - mean ** 2).clip(lower=0) ** .5
        q = Q[Q.factor == f]
        g = q.groupby(["row", "budget_ms"], sort=False)
        several = J[J.factor == f].groupby(["row", "budget_ms"], sort=False).calls.apply(lambda v: (v > 1).mean())
        moves = q.groupby("row", sort=False).agg(single=("moves", "mean"), pairs=("transfers", "mean"), tie=("tie_moves", "mean"),
                                                    **({"search_ms": ("search_ms", "median")} if "search_ms" in q else {}))
        out += [f"\n===== {f} x devices jobs; batches per layout and deadline {n}; decision time: {charge}",
                "mean reported loss, % (layouts weighted equally)\n" + mean.T.assign(mean=lambda y: y.mean(axis=1)).round(4).to_string(),
                "\nstandard deviation over batches, percentage points\n" + sd.T.round(3).to_string(),
                "\n99th percentile, % (batches pooled)\n" + x.groupby("budget_ms").quantile(.99).T.round(3).to_string(),
                "\npaired differences, percentage points [95% over batches]", *differences(x, rng),
                "\nbatches with the plan of row 1, %\n" + (100 * g.same_as_1.mean()).unstack().loc[rows].round(0).to_string(),
                "\nplanned E[max Z] of the row's plan, mean x 1e-6 (gap units)\n" + (1e6 * g.emax.mean()).unstack().loc[rows].round(2).to_string(),
                "\njobs with several calls, %\n" + (100 * several).unstack().loc[rows].round(0).to_string(),
                "\nmoves (single / pairs / tie rule, mean) and search time (median ms; not measured idle)\n" + moves.loc[rows].round(2).to_string()]
    return [line for part in out for line in part.split("\n")]
