"""The paper's tables of simulated batch losses on the test split, written as printed. Every function takes the wide table
(layout, deadline_ms, batch) x method of batch losses (`with_bounds`); means weigh the layouts equally, medians and percentiles pool
the batches of all layouts."""
from __future__ import annotations

from collections.abc import Mapping
from typing import cast

import pandas as pd

from ...fitting.single_best import pick_single_best
from ..double_load import LOAD_TABLE
from ..export import ALGORITHMS, METHODS
from ..statistics import weighting
from ..statistics.bootstrap_as_run import layout_interval
from .contrasts import contrast
from .style import (BEST_PAIR, CHOSEN, DEADLINES, EMPTY, GREEDY, LAYOUTS, MAIN, MEAN, MODOS, ORACLE, RULE, SECONDS, SINGLE_BEST, STATIC,
                    WATER_FILLING, bold, number, row, section, tabular, with_interval)

GROUPS: dict[str, dict[str, str]] = {
    "no instance-specific quality prediction": {
        SINGLE_BEST: "single best solver", "water_filling+training_mean": "training mean, water-filling",
        MEAN: "training mean, local search", STATIC: MAIN[STATIC]},
    "selection job by job, jobs with more couplings first": {
        "independent_by_size+knn": "$k$NN, job by job", "independent_by_size+forest": "forest, job by job"},
    "greedy assignment by fallback penalty": {"greedy+knn": "$k$NN, greedy assignment", GREEDY: MAIN[GREEDY]},
    "pairs first, then lengths": {
        "pairs_first_modos+knn": r"$k$NN, Mod\'os et al., adapted", MODOS: r"forest, Mod\'os et al., adapted",
        "pairs_first_quality+knn": "$k$NN, best pair first", BEST_PAIR: "forest, best pair first"},
    "planned together, one call per job": {"water_filling+knn": "$k$NN, water-filling", WATER_FILLING: MAIN[WATER_FILLING]},
    "several calls per job": {
        "copies_from_empty+knn": "$k$NN, local search from an empty plan", EMPTY: MAIN[EMPTY], "copies+knn": "$k$NN, local search",
        CHOSEN: MAIN[CHOSEN]}}
TWO_BLOCKS = r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}"


def single_best_picks(validation: pd.DataFrame) -> dict[tuple[str, float], str]:
    """(layout, deadline_ms) -> the queue with the lowest mean batch loss on validation."""
    losses = {(str(k[0]), float(k[1]), a): x[f"queue+{a}"].to_list()
              for k, x in ((cast(tuple, k), x) for k, x in validation.groupby(["layout", "deadline_ms"])) for a in ALGORITHMS}
    return pick_single_best(losses)


def with_bounds(test: pd.DataFrame, picks: Mapping[tuple[str, float], str], oracle: pd.Series) -> pd.DataFrame:
    """The test losses with two more columns: the single best solver and the oracle (loss by the same index)."""
    if not oracle.index.equals(test.index):
        raise ValueError("the oracle covers other batches")
    best = [test.at[k, f"queue+{picks[k[0], k[1]]}"] for k in cast("list[tuple]", test.index.to_list())]
    return test.assign(**{SINGLE_BEST: best, ORACLE: oracle})


def decision_ranges(overhead: pd.DataFrame, features: pd.DataFrame, picks: Mapping[tuple[str, float], str]) -> dict[str, tuple[float, float]]:
    """Per method of the main table the smallest and largest decision time over the layouts, ms: its measured planning (for the
    static portfolio the timing predictions alone) and the median over the test batches of their slowest feature extraction."""
    slowest = features.loc[features.split == "test"].groupby("k").features_max_ms.median()
    at = overhead.set_index(["model", "policy", "layout"])

    def times(model: str, policy: str, column: str = "total_ms", layouts: tuple[str, ...] = tuple(LAYOUTS)) -> tuple[float, float]:
        ms = [float(cast(float, at.at[(model, policy, x), column])) + float(slowest[at.at[(model, policy, x), "k"]]) for x in layouts]
        return min(ms), max(ms)
    singles = [times(f"single_{a}", "queue", layouts=(layout,))[0] for (layout, _), a in picks.items()]
    return {STATIC: times("best_single", "minmax_wf", "timing_ms"), GREEDY: times("et_q_plain", "greedy"),
            WATER_FILLING: times("et_q_plain", "minmax_wf"), EMPTY: times("et_q_plain", "cp_Et"), CHOSEN: times("et_q_plain", "cp_Et"),
            "copies+knn": times("knn_euclid", "cp_Et"), SINGLE_BEST: (min(singles), max(singles))}


def main(T: pd.DataFrame, decision: Mapping[str, tuple[float, float]]) -> str:
    M, P90, rows = weighting.layout_mean(T), weighting.pooled_quantile(T, .9), []
    for m, name in {**MAIN, SINGLE_BEST: SINGLE_BEST, ORACLE: ORACLE}.items():
        time = "0" if m == ORACLE else "{:.0f}--{:.0f}".format(*decision[m])
        cells = [name, *(f"{M.at[B, m]:.3f}" for B in DEADLINES), *(f"{P90.at[B, m]:.2f}" for B in DEADLINES), time]
        rows += [RULE] * (m == SINGLE_BEST) + [row(bold(cells) if m == CHOSEN else cells)]
    head = [r"& \multicolumn{5}{c}{mean} & \multicolumn{5}{c}{90th percentile} & $\Dhat$ \\", TWO_BLOCKS, rf"policy & {SECONDS} & {SECONDS} & (ms) \\"]
    return tabular(r"l@{\hspace{6pt}}rrrrr@{\hspace{10pt}}rrrrr@{\hspace{8pt}}r", head, rows)


def policies(T: pd.DataFrame) -> str:
    M, median, rows = weighting.layout_mean(T), weighting.pooled_quantile(T, .5), []
    for title, methods in GROUPS.items():
        rows += [RULE] * bool(rows) + [section(title, 11)]
        for m, name in methods.items():
            cells = [name, *(f"{t.at[B, m]:.3f}" for t in (M, median) for B in DEADLINES)]
            rows.append(row(bold(cells) if m == CHOSEN else cells))
    head = [r"& \multicolumn{5}{c}{mean} & \multicolumn{5}{c}{median} \\", TWO_BLOCKS, rf"policy & {SECONDS} & {SECONDS} \\"]
    return tabular("lrrrrrrrrrr", head, rows)


def contrasts(T: pd.DataFrame, families: pd.Series) -> str:
    """Every method minus the chosen one, interval over families; a dagger where only the interval over batches excludes zero."""
    rows: list[str] = []
    for title, methods in {**GROUPS, "measured profiles, actual call times, no decision time": {ORACLE: ORACLE}}.items():
        rows += [RULE] * bool(rows) + [section(title, 6)]
        for m, name in methods.items():
            if m != CHOSEN:
                found = [contrast(T, families, m, CHOSEN, B) for B in DEADLINES]
                rows.append(row([name, *(with_interval(c.mean, *c.family) + r"$^\dagger$" * c.batches_only for c in found)]))
    return tabular("lrrrrr", [rf"policy $-$ chosen & {SECONDS} \\"], rows)


def layouts(T: pd.DataFrame) -> str:
    M, rows = weighting.cell_means(T), []
    names = {CHOSEN: "chosen", STATIC: "static portfolio", MEAN: "training mean, local search", SINGLE_BEST: SINGLE_BEST, ORACLE: ORACLE}
    for x, printed in LAYOUTS.items():
        rows += [RULE] * bool(rows)
        for m, name in names.items():
            cells = [f"{M.at[(x, B), m]:.3f}" for B in DEADLINES]
            rows.append(row([printed, name, *bold(cells)] if m == CHOSEN else ["", name, *cells]))
    return tabular("llrrrrr", [rf"layout & policy & {SECONDS} \\"], rows)


def layout_differences(T: pd.DataFrame) -> str:
    """Per layout the difference to the chosen method, interval over the layout's batches."""
    rows: list[str] = []
    for x, printed in LAYOUTS.items():
        rows += [RULE] * bool(rows)
        for m, first, name in ((STATIC, printed, "static portfolio"), (WATER_FILLING, "", "forest, water-filling")):
            d = [(T[m] - T[CHOSEN]).loc[(x, B)].to_numpy() for B in DEADLINES]
            rows.append(row([first, name, *(with_interval(v.mean(), *layout_interval(v)) for v in d)]))
    return tabular("llrrrrr", [rf"layout & policy $-$ chosen & {SECONDS} \\"], rows)


def better_and_worse(T: pd.DataFrame, by: float) -> tuple[pd.Series, pd.Series]:
    """Pooled share (0..1) of batches on which the chosen method is better / worse than the static portfolio by more than `by`."""
    d = cast(pd.Series, T[STATIC] - T[CHOSEN])
    return weighting.pooled_share_above(d, by), weighting.pooled_share_above(-d, by)


def distribution(T: pd.DataFrame) -> str:
    rows = []
    for m, name in ((CHOSEN, "chosen policy"), (STATIC, "static portfolio"), (ORACLE, ORACLE)):
        x = cast(pd.Series, T[m])
        for label, values, digits in (("median", weighting.pooled_quantile(x, .5), 3), ("90th percentile", weighting.pooled_quantile(x, .9), 2),
                                      ("99th percentile", weighting.pooled_quantile(x, .99), 2),
                                      (r"share of the worst 1\% in the sum (\%)", 100 * weighting.worst_share(x), 0)):
            rows.append(row([name if label == "median" else "", label, *(f"{values[B]:.{digits}f}" for B in DEADLINES)]))
        rows.append(RULE)
    for first, label, share in zip(("chosen against static", ""), (r"better on (\%)", r"worse on (\%)"), better_and_worse(T, .01)):
        rows.append(row([first, label, *(f"{100 * share[B]:.0f}" for B in DEADLINES)]))
    return tabular("llrrrrr", [rf"& & {SECONDS} \\"], rows)


def one_call(T: pd.DataFrame, families: pd.Series) -> str:
    """The forest with one call per job: mean, median, and the difference to water-filling with its interval over families."""
    M, median, rows = weighting.layout_mean(T), weighting.pooled_quantile(T, .5), []
    for m, name in ((GREEDY, "greedy assignment"), (MODOS, r"pairs first, Mod\'os et al."), (BEST_PAIR, "pairs first, best pair"),
                    (WATER_FILLING, "together (water-filling)")):
        rows += [row([name, "mean", *(f"{M.at[B, m]:.3f}" for B in DEADLINES)]), row(["", "median", *(f"{median.at[B, m]:.3f}" for B in DEADLINES)])]
        if m != WATER_FILLING:
            found = [contrast(T, families, m, WATER_FILLING, B) for B in DEADLINES]
            rows += [row(["", "minus together", *(with_interval(c.mean, *c.family) for c in found)]), RULE]
    return tabular("llrrrrr", [rf"planning & & {SECONDS} \\"], rows)


def starts(T: pd.DataFrame) -> str:
    M, rows = weighting.layout_mean(T), []
    for predictor, printed in (("forest", "forest"), ("knn", "$k$NN")):
        rows += [RULE] * bool(rows)
        for m, name in (("copies", "water-filling"), ("copies_from_empty", "empty plan"), ("copies_first_pass", "empty plan, no exchanges")):
            rows.append(row([printed if m == "copies" else "", name, *(f"{M.at[B, f'{m}+{predictor}']:.3f}" for B in DEADLINES)]))
    return tabular("llrrrrr", [rf"predictor & start & {SECONDS} \\"], rows)


def load(table: pd.DataFrame) -> str:
    """double_load.load_table as printed, the lowest loss of each deadline and load in bold."""
    rows = []
    for B in DEADLINES:
        cells = [f"{B / 1000:g}~s"]
        for m in LOAD_TABLE:
            for w in ("D", "2D"):
                lowest = min(float(table.at[B, (k, w)]) for k in LOAD_TABLE)
                text = number(float(table.at[B, (m, w)]))
                cells += bold([text]) if table.at[B, (m, w)] == lowest else [text]
        rows.append(row(cells))
    head = [r" & \multicolumn{2}{c}{Static portfolio} & \multicolumn{2}{c}{Water-filling} & \multicolumn{2}{c}{Local search} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}", r"Deadline & $D$ & $2D$ & $D$ & $2D$ & $D$ & $2D$ \\"]
    return tabular("lrrrrrr", head, rows)


def closed_gap(T: pd.DataFrame, method: str = CHOSEN) -> pd.Series:
    """Share (0..1) of the way from the single best solver's mean batch loss to the oracle's that a method covers."""
    M = weighting.layout_mean(T)
    return cast(pd.Series, (M[SINGLE_BEST] - M[method]) / (M[SINGLE_BEST] - M[ORACLE]))


def selection(ranks: pd.DataFrame) -> str:
    """The selection on validation (fitting.selection.select(...).ranks): mean rank and how often first, best first."""
    planners = {("water_filling", ""): "water-filling", ("local_search", "yes"): "local search",
                ("local_search", "no"): "local search, without exchanges between two jobs"}
    names = {"forest": "forest", "knn": "$k$NN", "training_mean": "training mean"}
    policies = {p.id: p for p in METHODS.values()}
    rows = [row([names[policies[p].predictor], planners[policies[p].planner, policies[p].transfers], f"{rank:.2f}", str(int(first))])
            for p, rank, first in zip(ranks.policy, ranks.mean_rank, ranks.cells_first)]
    return tabular("llrr", [r"predictor & planner & mean rank & times first \\"], rows)
