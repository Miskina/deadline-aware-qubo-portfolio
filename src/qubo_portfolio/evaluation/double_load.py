"""Twice as many jobs as devices (paper, Sec. 6 "Decision overhead and batch size", App. C; design note 22): the main table's six
methods on batches of 2D jobs, with the decision times measured at that size.

The planners are the main table's, with their defaults; only the batches, the decision times and the static portfolio's recipes
(chosen again on training batches of the same size) differ."""
from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..execution import simulate
from ..scheduling.baselines.modos import Modos
from ..scheduling.baselines.static import Recipe, StaticPortfolio
from ..scheduling.local_search import LocalSearch
from ..scheduling.problem import Batch, Planner, Prediction, calls
from ..scheduling.sequencing import LaunchOrder
from ..scheduling.starts import empty_start
from ..scheduling.waterfill import WaterFilling
from .export import MAIN_TABLE
from .main_table import CHOSEN, NAMES, ROUNDS
from .statistics import weighting
from .statistics.bootstrap_as_run import sequential_intervals

FACTOR = 2                                                        # jobs per device
LAYOUTS = ("cpu_gpu", "cpu_gpu_strix", "cpu_gpu_strix_fpga")
STATIC, MODOS, MEAN, WATER_FILLING, EMPTY, LOCAL_SEARCH = MAIN_TABLE
LOAD_TABLE = (STATIC, WATER_FILLING, LOCAL_SEARCH)                # the columns of the paper's tab:load
WF, LS = "minmax_wf", "cp_Et"                                     # the run's names in the measured decision times
CELL = ["layout", "deadline_ms"]
Reader = Callable[[int, str, int], np.ndarray]                    # (job, configuration, N) -> the lowest gaps, as simulate.values reads


@dataclass(frozen=True)
class Method:
    """A planner, the prediction it reads ("" for none) and the order in which its values are read."""
    planner: Planner
    prediction: str
    order: str


def methods(recipe: str, caps: Mapping[str, int]) -> dict[str, Method]:
    """The six methods of a (layout, deadline), with the static portfolio's recipe there; names as in the export."""
    return {STATIC: Method(StaticPortfolio(Recipe.parse(recipe), caps), "", "gap_first"),
            MODOS: Method(Modos(), "forest", "energy_first"),
            MEAN: Method(LocalSearch(), "training_mean", "gap_first"),
            WATER_FILLING: Method(WaterFilling(), "forest", "energy_first"),
            EMPTY: Method(empty_start(), "forest", "gap_first"),
            LOCAL_SEARCH: Method(LocalSearch(), "forest", "gap_first")}


def _charges(timing: float, wf: Sequence[float], ls: Sequence[float], mean_wf: Sequence[float], knn_ls: Sequence[float]) -> dict[str, float]:
    """Decision time per method from (predictor, preparation, solve) of each measured pair, summed in the run's order."""
    parts = {STATIC: 0.0, MODOS: sum(wf), MEAN: mean_wf[0] + knn_ls[1] + knn_ls[2], WATER_FILLING: sum(wf), EMPTY: sum(ls), LOCAL_SEARCH: sum(ls)}
    return {m: timing + ms for m, ms in parts.items()}


def decision_ms(charge: pd.DataFrame, factor: int = FACTOR) -> dict[tuple[str, str], float]:
    """{(method, layout): ms without features} at `factor` jobs per device, from the measured medians (charge.csv)."""
    at = {(str(r.layout), str(r.what)): (float(r.predictor_ms), float(r.prep_ms), float(r.solve_ms))
          for r in charge.loc[charge.factor == factor].itertuples()}
    return {(m, x): ms for x in LAYOUTS for m, ms in _charges(
        at[x, "timing"][0], at[x, f"et_q_plain|{WF}"], at[x, f"et_q_plain|{LS}"], at[x, f"best_single|{WF}"], at[x, f"knn_euclid|{LS}"]).items()}


def decision_ms_of_run(overhead: pd.DataFrame) -> dict[tuple[str, str], float]:
    """The same at one job per device, from the run's own decision times (overhead_plan.csv)."""
    o = overhead
    at = {(str(x), f"{m}|{p}"): (float(a), float(b), float(c), float(t)) for x, m, p, a, b, c, t in zip(
        o.layout, o.model, o.policy, o.predictor_ms, o.assemble_ms, o.solve_ms, o.timing_ms)}
    return {(m, x): ms for x in LAYOUTS for m, ms in _charges(
        at[x, f"best_single|{WF}"][3], at[x, f"et_q_plain|{WF}"][:3], at[x, f"et_q_plain|{LS}"][:3], at[x, f"best_single|{WF}"][:3],
        at[x, f"knn_euclid|{LS}"][:3]).items()}


@dataclass(frozen=True)
class Outcome:
    """One batch under one method, per job in the batch's order: the reported value and the number of planned calls; and the
    planner's own time."""
    values: tuple[float, ...]
    calls: tuple[int, ...]
    plan_s: float


def play(method: Method, batch: Batch, predictions: Mapping[str, Prediction], measured: simulate.Measured,
         readers: Mapping[str, Reader]) -> Outcome:
    """Plan the batch, launch and cut it, and read the values."""
    t0 = time.perf_counter()
    planner = method.planner
    plan = (planner.plan(batch) if isinstance(planner, StaticPortfolio) else planner.plan(batch, predictions[method.prediction])).plan
    seconds = time.perf_counter() - t0
    done = simulate.run(LaunchOrder().schedule(plan, batch), batch, measured)
    values = simulate.values(done, batch, readers[method.order])
    return Outcome(tuple(float(values[n]) for n in batch.jobs), tuple(len(calls(plan, n)) for n in batch.jobs), seconds)


def losses(jobs: pd.DataFrame) -> pd.DataFrame:
    """(layout, deadline_ms, batch) x method, the largest job loss, from job rows (method, layout, deadline_ms, batch, loss)."""
    W = jobs.groupby(["method", *CELL, "batch"]).loss.max().unstack("method")
    return W[list(MAIN_TABLE)]


def _cells(W: pd.DataFrame, method: str) -> list[list[np.ndarray]]:
    """The paired differences method - chosen, per deadline and layout."""
    d = W[method] - W[CHOSEN]
    return [[x.to_numpy() for _, x in g.groupby("layout")] for _, g in d.groupby("deadline_ms")]


def differences(W: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """method, deadline_ms, mean difference to the chosen method over the layouts (pp) and its 95 % interval over batches within
    layouts. `rng` is consumed method after method, deadline after deadline: for the run's intervals pass the generator as its
    check left it (`bootstrap_as_run.more_jobs_generator`)."""
    others = [m for m in MAIN_TABLE if m != CHOSEN]
    deadlines = sorted(set(W.index.get_level_values("deadline_ms")))
    cells = [c for m in others for c in _cells(W, m)]
    intervals = sequential_intervals(cells, rng, ROUNDS)
    keys = [(m, B) for m in others for B in deadlines]
    return pd.DataFrame([(m, B, float(np.mean([e.mean() for e in ds])), lo, hi) for (m, B), ds, (lo, hi) in zip(keys, cells, intervals)],
                        columns=pd.Index(["method", "deadline_ms", "difference", "low", "high"]))


def text(jobs: pd.DataFrame, decision: Mapping[tuple[str, str], float], split_tag: str, rng: np.random.Generator) -> str:
    """The summary as the run printed it, from job rows (method, layout, deadline_ms, batch, loss, calls)."""
    W, rows = losses(jobs), list(NAMES.values())
    N = W.rename(columns=NAMES).rename_axis(columns="row").rename_axis(index={"deadline_ms": "budget_ms"})
    cell = N.groupby(["budget_ms", "layout"]).mean()
    deadlines = N.index.get_level_values("budget_ms").nunique()
    sizes = {str(k): int(n) // deadlines for k, n in N.groupby("layout").size().items()}
    D = pd.Series({(NAMES[m], x): ms for (m, x), ms in decision.items()}).unstack()
    out = [f"{split_tag}: batches per layout {sizes}; charged decision without features, ms:", D.loc[rows].round(0).to_string(),
           "\nmean reported loss, %\n" + cell.groupby("budget_ms").mean().T.assign(mean=lambda x: x.mean(axis=1)).round(3).to_string(),
           "\nby layout, mean over deadlines, %\n" + cell.groupby("layout").mean().T.round(3).to_string(),
           "\n90th percentile, %\n" + N.groupby("budget_ms").quantile(.9).T.round(3).to_string(),
           "\ndifference to the selected pair, percentage points [95% over batches]"]
    means = weighting.cell_means(W)
    for m, g in differences(W, rng).groupby("method", sort=False):
        name = str(m)
        each = "; ".join(f"{B / 1000:g} s {d:+.3f} [{lo:+.3f}, {hi:+.3f}]" for B, d, lo, hi in zip(g.deadline_ms, g.difference, g.low, g.high))
        out.append(f"  {NAMES[name]}: {each}; selected lower in {int((means[CHOSEN] < means[name]).sum())} of {len(cell)} cells")
    g = jobs.assign(row=jobs.method.map(NAMES), budget_ms=jobs.deadline_ms).groupby(["row", "budget_ms"]).calls
    several, none = (100 * g.apply(lambda x: (x > 1).mean()), 100 * g.apply(lambda x: (x == 0).mean()))
    out += ["\njobs with several calls / without a call, %", several.unstack().loc[rows].round(0).to_string(),
            none.unstack().loc[rows].round(2).to_string()]
    return "\n".join(out)


def load_table(single: pd.DataFrame, double: pd.DataFrame) -> pd.DataFrame:
    """tab:load: deadline x (method, workload "D" or "2D"), the mean batch loss with the study's layouts weighted equally, from the
    batch losses at one job per device (any layouts; the study's are kept) and at two."""
    one = single.loc[single.index.get_level_values("layout").isin(LAYOUTS)]
    parts = {"D": weighting.layout_mean(one), "2D": weighting.layout_mean(double)}
    return pd.DataFrame({(m, w): t[m] for m in LOAD_TABLE for w, t in parts.items()})
