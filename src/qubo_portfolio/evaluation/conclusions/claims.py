"""The paper's conclusions, each as statements that hold or not and comparisons that pass their test or not (design note 28)."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import pandas as pd

from ..paper.contrasts import without_worst
from ..paper.style import CHOSEN, DEADLINES, EMPTY, GREEDY, MEAN, MODOS, SINGLE_BEST, STATIC, WATER_FILLING, of
from ..statistics import weighting
from .spread import percentile_99, smaller, standard_deviation
from .tests import above_zero, above_zero_together, at_least, blocks, by_batches, by_groups, within_margin

FROM_1S = DEADLINES[1:]
THRESHOLDS = (.01, .1, .3, 1.)   # a change of batch loss counts from here, percentage points; the paper's is 0.1
KEPT_WITH = .9       # confidence
MARGIN = .05         # percentage points of batch loss (author, 22 Dec)
JOBS_IN_BLOCK = 24
ONE_OR_SEVERAL = {"expected maximum regret": ("2 E[max] one", "1 E[max] several"),
                  "maximum expected regret": ("5 A one", "4 A several"),
                  "regret on the average profile": ("7 B one", "6 B several")}


@dataclass(frozen=True)
class Statement:
    """What the paper says, what the numbers give, and whether they agree."""
    text: str
    found: str
    holds: bool


@dataclass(frozen=True, eq=False)
class Comparison:
    """A tested comparison and the deadlines (ms) the claim names."""
    text: str
    table: pd.DataFrame
    claimed: tuple[int, ...] = DEADLINES

    def verdicts(self) -> dict[int, str]:
        """deadline -> supports, against or unclear."""
        return {int(str(B)): "supports" if r.passes else "against" if r.against else "unclear" for B, r in self.table.iterrows()}

    @property
    def passes(self) -> bool:
        return set(self.claimed) <= set(self.table.index[self.table.passes.astype(bool)])


@dataclass(frozen=True, eq=False)
class Conclusion:
    title: str
    statements: list[Statement] = field(default_factory=list)
    comparisons: list[Comparison] = field(default_factory=list)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)   # reported without a verdict: title -> rows x deadline
    caveat: str = ""
    indications: list[Comparison] = field(default_factory=list)     # shown, not counted


def _lower_everywhere(losses: pd.DataFrame, other: str, name: str) -> Statement:
    cells = losses.groupby(["layout", "deadline_ms"]).ngroups
    n = weighting.cells_lower(of(losses, CHOSEN), of(losses, other))
    return Statement(f"lower mean than the {name} in every combination of layout and deadline", f"{n} of {cells}", n == cells)


def joint_planning(test: pd.DataFrame, families: pd.Series, best_on_validation: str) -> Conclusion:
    """test: batch losses, (layout, deadline_ms, batch) x method; families: of our policy's worst job; the method validation selects."""
    M, draw = weighting.layout_mean(test), by_groups(families)
    less = 100 * weighting.relative_reduction(of(M, CHOSEN), of(M, STATIC))
    low, high = round(float(less.min())), round(float(less.max()))
    rest = weighting.layout_mean((of(test, STATIC) - of(test, CHOSEN)).loc[without_worst(test, STATIC, CHOSEN)])
    pairs = ((STATIC, CHOSEN, "static portfolio - ours", DEADLINES), (MODOS, CHOSEN, "Módos adapted - ours", DEADLINES),
             (MEAN, CHOSEN, "training mean, local search - ours", DEADLINES), (GREEDY, WATER_FILLING, "greedy - water-filling", FROM_1S))
    return Conclusion("1. Joint planning is better", [
        Statement("forest with local search has the best mean rank on validation", best_on_validation, best_on_validation == CHOSEN),
        Statement("41-54 % below the static portfolio", f"{low}-{high} %", (low, high) == (41, 54)),
        Statement("lead over the static portfolio persists without the worst 1 % of batches of either", f"{rest.min():.3f} to {rest.max():.3f} points", bool((rest > 0).all())),
        _lower_everywhere(test, STATIC, "static portfolio"), _lower_everywhere(test, MEAN, "training mean"),
        _lower_everywhere(test, SINGLE_BEST, "single best solver")],
        [Comparison(name, above_zero(of(test, a) - of(test, b), draw), at) for a, b, name, at in pairs])


def changed(test: pd.DataFrame, method: str, threshold: float) -> tuple[pd.Series, pd.Series]:
    """Per batch 1 or 0: better, and worse, than water-filling by more than the threshold."""
    change = of(test, WATER_FILLING) - of(test, method)
    return (change > threshold).astype(float), (change < -threshold).astype(float)


def _by_threshold(text: str, differences: Mapping[float, pd.Series], families: pd.Series) -> list[Comparison]:
    """Tested together; differences are shares, printed in % of batches."""
    tables = above_zero_together({x: 100 * d for x, d in differences.items()}, by_groups(families))
    return [Comparison(f"{text}, by more than {x:g} points", t) for x, t in tables.items()]


def _counts(test: pd.DataFrame) -> pd.DataFrame:
    """Number of batches better and worse than water-filling, all layouts together."""
    rows = {f"{what}, {start}, > {x:g}": changed(test, m, x)[i].groupby("deadline_ms").sum().astype(int)
            for i, what in enumerate(("better", "worse")) for x in THRESHOLDS for start, m in (("our start", CHOSEN), ("empty start", EMPTY))}
    return pd.DataFrame(rows).T


def several_calls(objectives: pd.DataFrame) -> Conclusion:
    """objectives: the study's validation batch losses, columns factor (jobs per device), layout, budget_ms, batch and its rows. The
    study changes nothing but the number of calls."""
    comparisons, gains = [], []
    for factor, rows in objectives.rename(columns={"budget_ms": "deadline_ms"}).groupby("factor"):
        x = rows.set_index(["layout", "deadline_ms", "batch"]).sort_index()
        groups = by_groups(blocks(x.index, int(str(factor)), JOBS_IN_BLOCK))
        comparisons += [Comparison(f"one call - several calls, {name}, {factor} job{'s' if factor != 1 else ''} per device", above_zero(of(x, one) - of(x, several), groups))
                        for name, (one, several) in ONE_OR_SEVERAL.items()]
        gains += [float(weighting.layout_mean(of(x, one) - of(x, several)).mean()) for one, several in ONE_OR_SEVERAL.values()]
    return Conclusion("2a. Several calls per job help", [
        Statement("several calls lower the mean over the five deadlines, for every objective and load", f"{sum(g > 0 for g in gains)} of {len(gains)}", all(g > 0 for g in gains))], comparisons,
        caveat="validation batches on three layouts, every variant charged the same decision time")


def local_search(test: pd.DataFrame, families: pd.Series) -> Conclusion:
    """Our policy against water-filling alone. They differ in the number of calls, the objective, the search and the planning time."""
    p99 = [round(float(weighting.pooled_quantile(of(test, m), .99).loc[5000]), 2) for m in (WATER_FILLING, CHOSEN)]
    return Conclusion("2b. Local search improves on water-filling alone", [
        _less_spread(test, WATER_FILLING, "water-filling's", (4, 31)),
        Statement("99th percentile at 5 s falls from 1.37 to 0.89 %", f"{p99[0]} to {p99[1]} %", p99 == [1.37, .89])],
        [Comparison("water-filling - ours", above_zero(of(test, WATER_FILLING) - of(test, CHOSEN), by_groups(families)), FROM_1S),
         *_spread(test, families, WATER_FILLING, "water-filling"),
         *_by_threshold("batches better - worse than water-filling, %", {x: better - worse for x in THRESHOLDS for better, worse in [changed(test, CHOSEN, x)]}, families)],
        caveat="the two also differ in objective, search and planning time, so this is no evidence for several calls alone")


def initial_plan(test: pd.DataFrame, families: pd.Series) -> Conclusion:
    """The local search from the water-filling plan (ours) against the same search from the empty plan."""
    draw = by_groups(families)
    ours, empty = ({x: changed(test, m, x) for x in THRESHOLDS} for m in (CHOSEN, EMPTY))
    rarer = weighting.layout_mean(ours[.1][1]) < weighting.layout_mean(empty[.1][1])
    kept = {x: at_least(ours[x][0] * empty[x][0], empty[x][0], draw, KEPT_WITH) for x in THRESHOLDS}
    return Conclusion("2c. Starting the local search from the water-filling plan makes it more robust than from the empty plan", [
        Statement("batches get worse than under water-filling (by > 0.1 points) less often", f"at {int(rarer.sum())} of {len(rarer)} deadlines", bool(rarer.all())),
        _less_spread(test, EMPTY, "the empty start's", (15, 55))],
        [Comparison("start from the empty plan - ours", above_zero(of(test, EMPTY) - of(test, CHOSEN), draw)),
         *_by_threshold("batches worse than water-filling, %: empty start - ours", {x: empty[x][1] - ours[x][1] for x in THRESHOLDS}, families),
         *_spread(test, families, EMPTY, "empty start")],
        {f"improvements kept: of the batches the empty start improves, % that ours improves too (at least, with {100 * KEPT_WITH:g} % confidence)":
             pd.DataFrame({f"> {x:g}": [f"{100 * share:.0f} ({100 * low:.0f})" for share, low in zip(t.ratio, t.at_least)] for x, t in kept.items()}, index=kept[.1].index).T,
         "number of batches that change against water-filling": _counts(test)})


def _less_spread(test: pd.DataFrame, method: str, name: str, printed: tuple[int, int]) -> Statement:
    """By how many % the standard deviation of our batch loss is below the method's, smallest and largest over the deadlines."""
    ours, other = (weighting.moments(of(test, m)).sd for m in (CHOSEN, method))
    less = 100 * (1 - ours / other)
    found = round(float(less.min())), round(float(less.max()))
    return Statement(f"standard deviation {printed[0]}-{printed[1]} % below {name}", f"{found[0]}-{found[1]} %", found == printed)


def _spread(test: pd.DataFrame, families: pd.Series, method: str, name: str) -> list[Comparison]:
    return [Comparison(f"{what} of batch loss: {name} - ours", smaller(of(test, method), of(test, CHOSEN), families, statistic))
            for what, statistic in (("standard deviation", standard_deviation), ("99th percentile", percentile_99))]


def growth(single: pd.Series, double: pd.Series) -> pd.Series:
    """Per doubled batch: its difference minus the mean of the two ordinary batches with the same jobs (2 b and 2 b + 1)."""
    layout, deadline, batch = (double.index.get_level_values(i) for i in range(3))
    halves = [single.reindex(pd.MultiIndex.from_arrays([layout, deadline, 2 * batch + k])).to_numpy() for k in (0, 1)]
    g = double - (halves[0] + halves[1]) / 2
    if g.isna().any():
        raise ValueError("a doubled batch without its two ordinary batches")
    return g


def more_jobs(test: pd.DataFrame, double: pd.DataFrame) -> Conclusion:
    """double: the test batch losses with two jobs per device."""
    groups = by_groups(blocks(double.index, 2, JOBS_IN_BLOCK))
    at_two = of(double, STATIC) - of(double, CHOSEN)
    return Conclusion("3. The advantage over the static portfolio grows with more jobs than devices",
                      [_lower_everywhere(double, STATIC, "static portfolio")],
                      [Comparison("static portfolio - ours, 2 jobs per device", above_zero(at_two, groups)),
                       Comparison("growth of static portfolio - ours, from 1 to 2 jobs per device", above_zero(growth(of(test, STATIC) - of(test, CHOSEN), at_two), groups))])


def live_agreement(live: Mapping[str, pd.DataFrame]) -> Conclusion:
    """live: split -> loss_live and loss_sim per (layout, deadline_ms, batch), the batches numbered in the order of their jobs."""
    statements, comparisons, blocked = [], [], []
    for split, x in live.items():
        d = of(x, "loss_live") - of(x, "loss_sim")
        apart = weighting.layout_mean(d).abs().reindex(list(FROM_1S)).max()
        statements.append(Statement(f"{split}: mean live and simulated loss within 0.01 points from 1 s", f"at most {apart:.4f}", bool(apart < .01)))
        comparisons.append(Comparison(f"{split}: live - simulated within +-{MARGIN} points", within_margin(d, by_batches, MARGIN), FROM_1S))
        blocked.append(Comparison(f"{split}: the same, in blocks of 12 jobs", within_margin(d, by_groups(blocks(x.index, 1, 12)), MARGIN), FROM_1S))
    return Conclusion("4. Live execution matches simulation", statements, comparisons, indications=blocked,
                      caveat="the runs show no rare long delay, and cannot rule one out: the blocks are five, the same jobs on every layout")
