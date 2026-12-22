"""How the paper names and prints: layouts, methods, deadlines, numbers and LaTeX tables."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import cast

import pandas as pd

STATIC, GREEDY, WATER_FILLING = "static_portfolio", "greedy+forest", "water_filling+forest"
EMPTY, CHOSEN, KNN = "copies_from_empty+forest", "copies+forest", "copies+knn"
MEAN, MODOS, BEST_PAIR = "copies+training_mean", "pairs_first_modos+forest", "pairs_first_quality+forest"
SINGLE_BEST, ORACLE = "single best solver", "oracle"   # not methods of the export: columns added by comparison_tables.with_bounds
DEADLINES = (500, 1000, 2000, 3000, 5000)              # ms
LAYOUTS = {"cpu_gpu": "CPU, GPU", "cpu_strix": "CPU, M2", "cpu_fpga": "CPU, FPGA", "cpu_gpu_strix": "CPU, GPU, M2",
           "cpu_gpu_fpga": "CPU, GPU, FPGA", "cpu_gpu_strix_fpga": "CPU, GPU, M2, FPGA"}
MAIN = {STATIC: "static time-shared portfolio", GREEDY: "forest, greedy assignment", WATER_FILLING: "forest, water-filling",
        EMPTY: "forest, local search from an empty plan", CHOSEN: "forest, local search (chosen)", KNN: "$k$NN, local search"}
SECONDS = " & ".join(f"{B / 1000:g}~s" for B in DEADLINES)
RULE = r"\midrule"


def of(losses: pd.DataFrame, method: str) -> pd.Series:
    """One method's column."""
    return cast(pd.Series, losses[method])


def number(v: float) -> str:
    """Three decimals, a negative number in math mode."""
    s = f"{v:.3f}"
    return s if v >= 0 or s == "-0.000" else f"$-{-v:.3f}$"


def difference(v: float) -> str:
    """As `number`, but what rounds to zero has no sign."""
    return number(0.0 if abs(v) < 5e-4 else v)


def with_interval(v: float, low: float, high: float) -> str:
    return f"{difference(v)} [{difference(low)}, {difference(high)}]"


def bold(cells: Iterable[str]) -> list[str]:
    return [rf"\textbf{{{x}}}" for x in cells]


def row(cells: Iterable[str]) -> str:
    return " & ".join(cells) + r" \\"


def section(title: str, columns: int) -> str:
    return rf"\multicolumn{{{columns}}}{{l}}{{\emph{{{title}}}}} \\"


def tabular(columns: str, head: Sequence[str], rows: Sequence[str]) -> str:
    """A booktabs table. The paper's files start with comment lines naming their source; those are not part of it."""
    return "\n".join([rf"\begin{{tabular}}{{{columns}}}", r"\toprule", *head, RULE, *rows, r"\bottomrule", r"\end{tabular}"]) + "\n"
