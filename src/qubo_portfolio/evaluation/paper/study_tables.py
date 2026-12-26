"""The paper's tables of the smaller studies: live execution (Sec. 6), the planning objectives, twice as many jobs as devices and the
bootstrap groups (App. C). Mean batch losses, %, every layout weighted equally."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import cast

import pandas as pd

from .. import live
from ..statistics import weighting
from .contrasts import by_grouping
from .style import CHOSEN, DEADLINES, EMPTY, GREEDY, KNN, MEAN, MODOS, RULE, SECONDS, STATIC, WATER_FILLING, row, tabular

OBJECTIVES = ((r"Maximum regret on the average profile", "7 B one", "6 B several"), (r"$\max_j\mathbb E[Z_j]$ with tie-breaking", "5 A one", "4 A several"),
              (r"$\max_j\mathbb E[Z_j]$ without tie-breaking", None, "3 A several plain"), (r"$\mathbb E[\max_j Z_j]$ (chosen)", "2 E[max] one", "1 E[max] several"))
MORE_JOBS = {STATIC: "Static portfolio", MEAN: "Training mean", MODOS: r"Forest, Mod\'os et al.", WATER_FILLING: "Forest, water-filling",
             EMPTY: "Forest, local search from empty", CHOSEN: "Forest, local search"}
GROUPS = {"family, chosen": "Worst-job family (chosen policy)", "family, comparator": "Worst-job family (comparator)", "instance, chosen": "Worst instance (chosen policy)",
          "batch": "Batch", "all families": "All families in the batch"}
METHOD_NAMES = {GREEDY: "greedy", WATER_FILLING: "water-filling", KNN: "kNN with local search"}
COMPARED = ((GREEDY, 500), (WATER_FILLING, 500), (KNN, 1000), (KNN, 2000), (KNN, 3000))   # the paper's five whose interval contains zero or not depending on the group


def _unspaced(cells: Sequence[str]) -> str:
    """A row of the objectives table: the paper has no blank before its line ends."""
    return " & ".join(cells) + r"\\"


def live_table(runs: Mapping[str, pd.DataFrame]) -> str:
    """runs: split -> (layout, deadline_ms, batch) x (loss_live, loss_sim, late_ms)."""
    M = {s: weighting.layout_mean(x[["loss_live", "loss_sim"]]) for s, x in runs.items()}
    late = {s: live.lateness(x.reset_index().rename(columns={"deadline_ms": "budget_ms"})) for s, x in runs.items()}
    rows = []
    for B in DEADLINES:
        cells = [x for s in runs for x in (f"{M[s].at[B, 'loss_live']:.3f}", f"{M[s].at[B, 'loss_sim']:.3f}", f"{late[s].at[B, 'share']:.1f}", f"{late[s].at[B, 'longest']:.2f}")]
        rows.append(row([f"{B / 1000:g}~s", *cells]))
    columns = r" & Live loss & Simulated loss & Late & Max.\ delay" * len(runs)
    head = ["".join(rf" & \multicolumn{{4}}{{c}}{{{s.capitalize()}}}" for s in runs) + r" \\", r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}", rf"Deadline{columns} \\"]
    return tabular("lrrrrrrrr", head, rows)


def objectives(losses: pd.DataFrame) -> str:
    """losses: factor (jobs per device), layout, budget_ms, batch and a column per variant; the mean over the five deadlines."""
    x = losses.rename(columns={"budget_ms": "deadline_ms"}).set_index(["layout", "deadline_ms", "batch"])
    M = pd.DataFrame({w: weighting.layout_mean(cast(pd.DataFrame, x.loc[x.factor == w].drop(columns="factor"))).mean() for w in (1, 2)})
    rows = [_unspaced([name, *("---" if v is None else f"{M.at[v, w]:.3f}" for w in (1, 2) for v in pair)]) for name, *pair in OBJECTIVES]
    head = [r"& \multicolumn{2}{c}{$|\Jobs|=|\Devs|$} & \multicolumn{2}{c}{$|\Jobs|=2|\Devs|$}\\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
            _unspaced(["Planning objective", "One call", "Several", "One call", "Several"])]
    return tabular("lrrrr", head, rows)


def more_jobs(double: Mapping[str, pd.DataFrame]) -> str:
    """double: split -> (layout, deadline_ms, batch) x method with two jobs per device."""
    rows: list[str] = []
    for split, T in double.items():
        M = weighting.layout_mean(T)
        rows += [RULE] * bool(rows) + [rf"\multicolumn{{6}}{{l}}{{\emph{{{split.capitalize()} ({len(T) // len(DEADLINES)} batches per deadline)}}}}\\"]
        rows += [row([name, *(f"{M.at[B, m]:.3f}" for B in DEADLINES)]) for m, name in MORE_JOBS.items()]
    return tabular("lrrrrr", [rf"Policy & {SECONDS} \\"], rows)


def group_intervals(losses: pd.DataFrame, jobs: pd.DataFrame) -> pd.DataFrame:
    """grouping, method, deadline_ms, low, high: the 95 % interval of method - chosen, percentage points. The order among equally bad jobs
    is `jobs.source_order` (tie_order.paper_order)."""
    rows = [(grouping, m, B, *interval) for m, B in COMPARED for grouping, interval in by_grouping(losses, jobs, m, CHOSEN, B).items()]
    return pd.DataFrame(rows, columns=pd.Index(["grouping", "method", "deadline_ms", "low", "high"]))


def through_six_decimals(low: float) -> str:
    """Thousandths of a point as the paper has them: its study stored six decimals, and the table rounded those again."""
    return f"{1000 * float(f'{low:.6f}'):.2f}"


def rounded_twice(intervals: pd.DataFrame) -> list[str]:
    """The cells of the table that rounding once would print otherwise."""
    x = intervals
    return [f"{GROUPS[g]}, {METHOD_NAMES[m]} at {B / 1000:g} s: {through_six_decimals(low)} as in the paper, rounded twice; the value is {1000 * low:.6f}"
            for g, m, B, low in zip(x.grouping, x.method, x.deadline_ms, x.low) if through_six_decimals(low) != f"{1000 * low:.2f}"]


def bootstrap_groups(intervals: pd.DataFrame) -> str:
    """The lower ends, in thousandths of a percentage point."""
    low = intervals.set_index(["grouping", "method", "deadline_ms"]).low
    rows = [row([name, *(f"${through_six_decimals(float(low[g, m, B]))}$" for m, B in COMPARED)]) for g, name in GROUPS.items()]
    head = [r"Resampling group & Greedy & Water-filling & \multicolumn{3}{c}{$k$NN with local search} \\", r"\cmidrule(l){4-6}",
            rf"& {' & '.join(f'{B / 1000:g}~s' for _, B in COMPARED)} \\"]
    return tabular("@{}lrrrrr@{}", head, rows)
