"""The numbers of the text that come from simulated batches. Losses are batch losses in %; a mean weighs the layouts equally."""
from __future__ import annotations

from collections.abc import Mapping
from typing import cast

import pandas as pd

from .. import double_load
from ..loss import job_loss
from ..statistics import weighting
from ..statistics.bootstrap_as_run import more_jobs_generator
from . import comparison_tables, figures, maximum_regret
from .contrasts import contrast, without_worst
from .inputs import Inputs
from .numbers import ABSTRACT, APP_RESULTS, APP_SETUP, CONCLUSION, DISCUSSION, FROM_STORED, RESULTS, Number, span
from .style import BEST_PAIR, CHOSEN, DEADLINES, EMPTY, GREEDY, KNN, MEAN, MODOS, ORACLE, SINGLE_BEST, STATIC, WATER_FILLING, of

RUN, ORACLE_FILE, DOUBLE, CALLS = "main/test", "oracle/test", "double_load/test", "main/test"
REACHABLE = "the stored profiles and measured call times"


def _reductions(x: Inputs) -> list[Number]:
    M = weighting.layout_mean(x.losses)
    less, how = span(100 * weighting.relative_reduction(of(M, CHOSEN), of(M, STATIC))) + r"\%", "1 - chosen / static of the mean batch losses, smallest and largest over the deadlines"
    return [Number(file, quote, r"41--54\%", less, how, RUN) for file, quote in (
        (ABSTRACT, r"by 41--54\% relative to a static portfolio"), (CONCLUSION, r"reduced mean batch loss by 41--54\% relative to the static portfolio"),
        (RESULTS, r"batch loss by 41--54\% relative to the static portfolio across the five deadlines"))]


def _overall(x: Inputs, regrets: pd.DataFrame) -> list[Number]:
    T, M = x.losses, weighting.layout_mean(x.losses)
    cells, layouts = T.groupby(["layout", "deadline_ms"]).ngroups, T.index.get_level_values("layout").nunique()
    C = weighting.cell_means(T)
    ahead = cast(pd.Series, C[CHOSEN] < C[STATIC]).groupby("layout").all().sum()
    closed, to_oracle = comparison_tables.closed_gap(T), M[CHOSEN] - M[ORACLE]
    baselines = [weighting.cells_lower(of(T, CHOSEN), of(T, m)) for m in (STATIC, MEAN, SINGLE_BEST)]
    panels = {(a, b): [contrast(T, x.families, a, b, B).family[0] > 0 for B in DEADLINES] for a, b in ((STATIC, CHOSEN), (GREEDY, WATER_FILLING), (WATER_FILLING, CHOSEN))}
    after = {tuple(v) for k, v in panels.items() if k[0] != STATIC}
    return [
        Number(RESULTS, "The advantage holds in all six layouts", "six", {6: "six"}.get(ahead, str(ahead)), f"layouts (of {layouts}) where the chosen policy's mean batch loss is below the static portfolio's at every deadline", RUN),
        Number(RESULTS, r"reduces mean maximum regret by 74--83\%", r"74--83\%", span(maximum_regret.reductions(regrets)) + r"\%", "the same for the maximum regret (gap units)", f"{RUN}; {REACHABLE}"),
        Number(RESULTS, "stays above zero at every deadline", "every", "every" if all(panels[STATIC, CHOSEN]) else "not every", "lower end of the family interval of static - chosen", RUN),
        Number(RESULTS, "At deadlines of 1~s or longer, both changes reduce mean loss and the intervals", "1~s or longer", "1~s or longer" if after == {(False, True, True, True, True)} else str(after), "deadlines whose family intervals of greedy - water-filling and water-filling - chosen are above zero", RUN),
        Number(RESULTS, r"closes 94.2\% of the gap", "94.2", f"{100 * closed[500]:.1f}", "(single best - chosen) / (single best - oracle) at 0.5 s", f"{RUN}; {ORACLE_FILE}"),
        Number(RESULTS, r"at 0.5~s and 84.3\% at 5~s", "84.3", f"{100 * closed[5000]:.1f}", "the same at 5 s", f"{RUN}; {ORACLE_FILE}"),
        Number(RESULTS, "narrows from 0.155 to 0.052 percentage points", "0.155 to 0.052", f"{to_oracle[500]:.3f} to {to_oracle[5000]:.3f}", "chosen - oracle, mean batch loss at 0.5 and 5 s", f"{RUN}; {ORACLE_FILE}"),
        Number(APP_RESULTS, r"than the three baselines in all 30 combinations", "30", str(min(baselines)) if cells == 30 else f"{cells} cells", "cells where the chosen policy's mean is below the static portfolio's, the training mean's and the single best solver's", RUN),
        Number(APP_RESULTS, "and than water-filling in 29.", "29", str(weighting.cells_lower(of(T, CHOSEN), of(T, WATER_FILLING))), "the same against water-filling", RUN),
        Number(APP_RESULTS, "lower mean loss than $k$NN at all five deadlines", "five", {5: "five"}.get(n := int((M[CHOSEN] < M[KNN]).sum()), str(n)), "deadlines where forest, local search has a lower mean than kNN, local search", RUN),
        Number(APP_RESULTS, "Only at 5~s does the family bootstrap interval exclude zero", "5~s", " ".join(f"{B / 1000:g}~s" for B in DEADLINES if contrast(T, x.families, KNN, CHOSEN, B).family[0] > 0), "deadlines where the family interval of kNN - chosen is above zero", RUN)]


def _distribution(x: Inputs) -> list[Number]:
    T = x.losses
    up = weighting.share_above(of(T, WATER_FILLING) - of(T, CHOSEN), .1)
    down = {m: weighting.share_above(of(T, m) - of(T, WATER_FILLING), .1) for m in (CHOSEN, EMPTY)}
    sd = {m: weighting.moments(of(T, m)).sd for m in (CHOSEN, WATER_FILLING, EMPTY)}
    p99 = weighting.pooled_quantile(T, .99)
    keep = without_worst(T, STATIC, CHOSEN)
    better, worse = comparison_tables.better_and_worse(T, .01)
    percent = [100 * v for v in weighting.worst_share(of(T, CHOSEN))]
    fifth = all(.175 < v / 100 < .225 for v in percent)
    trimmed = all(contrast(T, x.families, STATIC, CHOSEN, B, keep).family[0] > 0 for B in DEADLINES)
    median = weighting.pooled_quantile(of(T, WATER_FILLING) - of(T, CHOSEN), .5)
    return [
        Number(RESULTS, r"The worst 1\% of batches account for about a fifth", "a fifth", "a fifth" if fifth else span(percent), f"the worst 1 % of batches' share of the chosen policy's summed loss: {span(percent)} % over the deadlines", RUN),
        Number(RESULTS, "its advantage over the static portfolio persists when they are excluded under either policy", "persists", "persists" if trimmed else "does not", "family intervals of static - chosen above zero at every deadline without the worst 1 % of batches of either", RUN),
        Number(RESULTS, "the median paired change is always zero", "zero", "zero" if (median == 0).all() else str(median.to_list()), "median of water-filling - chosen at every deadline, batches pooled", RUN),
        Number(RESULTS, r"by more than 0.1 percentage points on 11.6\%", "11.6", f"{100 * up[1000]:.1f}", "share of batches at 1 s with water-filling - chosen above 0.1, layouts weighted equally", RUN),
        Number(RESULTS, r"rises by that much on only 1.1\%", "1.1", f"{100 * down[CHOSEN][1000]:.1f}", "the same for chosen - water-filling", RUN),
        Number(RESULTS, r"roughly doubles from 1.1\% to 2.3\%", r"1.1\% to 2.3\%", rf"{100 * down[CHOSEN][1000]:.1f}\% to {100 * down[EMPTY][1000]:.1f}\%", "the same for the empty start", RUN),
        Number(RESULTS, r"standard deviation of batch loss falls by 4--31\%", "4--31", span(100 * (1 - sd[CHOSEN] / sd[WATER_FILLING])), "1 - chosen / water-filling of the standard deviations, layouts weighted equally", RUN),
        Number(RESULTS, r"of batch loss by 15--55\% relative to the empty start", "15--55", span(100 * (1 - sd[CHOSEN] / sd[EMPTY])), "the same against the empty start", RUN),
        Number(RESULTS, r"99th percentile falls from 1.37\% to 0.89\%", r"1.37\% to 0.89\%", rf"{p99.at[5000, WATER_FILLING]:.2f}\% to {p99.at[5000, CHOSEN]:.2f}\%", "pooled 99th percentiles at 5 s, water-filling and chosen", RUN),
        *(Number("tables/distribution_rows.tex", quote, printed, " & ".join(f"{100 * share[B]:.0f}" for B in DEADLINES), how, RUN) for quote, printed, share, how in (
            (r"better on (\%) & 54 & 49 & 43 & 39 & 35", "54 & 49 & 43 & 39 & 35", better, "batches (pooled) where static - chosen is above 0.01"),
            (r"worse on (\%) & 4 & 4 & 3 & 2 & 3", "4 & 4 & 3 & 2 & 3", worse, "batches (pooled) where chosen - static is above 0.01")))]


def _alternatives(x: Inputs) -> list[Number]:
    M = weighting.layout_mean(x.losses)
    pair, start = M[BEST_PAIR] - M[WATER_FILLING], M[EMPTY] - M[CHOSEN]
    highest = all(M.loc[B, [GREEDY, MODOS, BEST_PAIR, WATER_FILLING]].idxmax() == MODOS for B in DEADLINES)
    late = max(float(pair[B]) for B in DEADLINES if B >= 2000)
    return [
        Number(APP_RESULTS, r"gives the highest mean loss in \cref{tab:joint}", "highest", "highest" if highest else "not highest", "Módos adapted against the other one-call plans, every deadline", RUN),
        Number(APP_RESULTS, "shrinks from 0.13 percentage points at 0.5~s to about 0.01 or less from 2~s onwards", "0.13", f"{pair[500]:.2f}", "best pair first - water-filling, mean batch loss at 0.5 s", RUN),
        Number(APP_RESULTS, "to about 0.01 or less from 2~s onwards", "0.01", f"{late:.2f}", f"the same, the largest from 2 s ({late:.4f})", RUN),
        Number(APP_RESULTS, "to 0.024--0.033 percentage points", "0.024--0.033", span((start[B] for B in DEADLINES), 3), "empty start - chosen, mean batch loss, over the deadlines", RUN)]


def _calls(x: Inputs, timed: pd.DataFrame, pools: Mapping[str, str]) -> list[Number]:
    jobs = figures.calls_per_job(timed, pools)
    several, time = figures.several_calls(jobs), figures.device_time_in_mixed_batches(jobs)
    both = pd.concat([x.calls, x.validation_calls])
    how = "jobs with more than one planned call, layouts pooled, over the deadlines"
    return [
        Number(RESULTS, r"multiple calls to 54--57\% of Max-Cut jobs", "54--57", span(several["mqlib"]), how, CALLS),
        Number(RESULTS, r"and 13--16\% of generated jobs", "13--16", span(several["generated"]), how, CALLS),
        Number(RESULTS, "is 0.78 device-seconds per generated job", "0.78", f"{time.at[5000, 'generated'] / 1000:.2f}", "planned time summed over a job's calls at 5 s: mean per batch with both pools, then over those batches", CALLS),
        Number(RESULTS, "and 3.99 per Max-Cut job", "3.99", f"{time.at[5000, 'mqlib'] / 1000:.2f}", "the same for Max-Cut jobs", CALLS),
        Number(RESULTS, "over the 1,007 mixed batches", "1,007", f"{int(time.at[5000, 'batches']):,}", "batches at 5 s with jobs of both pools", CALLS),
        Number(APP_SETUP, "the chosen policy did so in 7 of its 63,125 calls", "7 of its 63,125", f"{int((both.N == 0).sum())} of its {len(both):,}", "planned calls of zero iterations, both splits", "main/{validation,test}")]


def _double(x: Inputs, decision: Mapping[tuple[str, str], float], batches_per_layout: tuple[int, ...]) -> list[Number]:
    """decision: double_load.decision_ms; batches_per_layout: the main experiment's batches of the study's layouts (the generator's state)."""
    W = x.double["test"]
    M, table = weighting.layout_mean(W), double_load.load_table(cast(pd.DataFrame, x.losses[list(double_load.MAIN_TABLE)]), W)
    grown = {w: table.at[500, (STATIC, w)] - table.at[500, (CHOSEN, w)] for w in ("D", "2D")}
    ms = {m: decision[m, double_load.LAYOUTS[-1]] for m in (CHOSEN, WATER_FILLING)}
    share = f"{100 * (ms[CHOSEN] - ms[WATER_FILLING]) / 500:.0f}"
    d = double_load.differences(W, more_jobs_generator(batches_per_layout))
    wf = d.loc[d.method == WATER_FILLING].set_index("deadline_ms")
    longer = " and ".join(", ".join(f"{B / 1000:g}" for B in wf.index if wf.low[B] > 0).rsplit(", ", 1))
    lower = {m: weighting.cells_lower(of(W, CHOSEN), of(W, m)) for m in (STATIC, MODOS, MEAN)}
    charge = "evidence/larger_batches/decision_time (measured)"
    return [
        Number(RESULTS, "in all 15 layout--deadline combinations", "15", str(lower[STATIC]), "2D jobs: cells where chosen is below static", DOUBLE),
        Number(APP_RESULTS, "and the training mean in all 15 settings", "15", str(min(lower[MODOS], lower[MEAN])), "2D jobs: cells where chosen is below Módos adapted and the training mean", DOUBLE),
        Number(RESULTS, "grows from 0.47 to 2.50 percentage points", "0.47 to 2.50", f"{grown['D']:.2f} to {grown['2D']:.2f}", "static - chosen at 0.5 s with D and with 2D jobs, three layouts", f"{RUN}; {DOUBLE}"),
        Number(RESULTS, "we reserve 223~ms for local search", "223", f"{ms[CHOSEN]:.0f}", "decision time without features, four devices, eight jobs", charge),
        Number(RESULTS, "and 157~ms for water-filling", "157", f"{ms[WATER_FILLING]:.0f}", "the same for water-filling", charge),
        Number(RESULTS, r"The difference alone takes up 13\% of the deadline", "13", share, "their difference over 500 ms", charge),
        Number(DISCUSSION, r"13\% of a 0.5~s deadline", "13", share, "the same", charge),
        Number(RESULTS, r"(0.793\% versus 0.886\%)", r"0.793\% versus 0.886\%", rf"{M.at[500, WATER_FILLING]:.3f}\% versus {M.at[500, CHOSEN]:.3f}\%", "mean batch loss at 0.5 s with 2D jobs, water-filling and chosen", DOUBLE),
        Number(RESULTS, r"$[-0.284,\,0.061]$", r"-0.284,\,0.061", rf"{wf.low[500]:.3f},\,{wf.high[500]:.3f}", "interval of water-filling - chosen at 0.5 s, batches resampled within layouts", DOUBLE),
        Number(RESULTS, "Local search has the lower mean at the four longer deadlines", "four", {4: "four"}.get(n := int((M[CHOSEN] < M[WATER_FILLING]).sum()), str(n)), "deadlines where chosen is below water-filling", DOUBLE),
        Number(RESULTS, "with intervals excluding zero at 1, 3 and 5~s", "1, 3 and 5", longer, f"deadlines whose interval is above zero (lower end at 1 s: {wf.low[1000]:.6f})", DOUBLE)]


def numbers(x: Inputs, timed: pd.DataFrame, regrets: pd.DataFrame, pools: Mapping[str, str], decision: Mapping[tuple[str, str], float], batches_per_layout: tuple[int, ...]) -> list[Number]:
    """timed: x.calls with their planned times, `planned_ms`; regrets: maximum_regret.batch_regrets; the others as in `_double`."""
    return [*_reductions(x), *_overall(x, regrets), *_distribution(x), *_calls(x, timed, pools), *_double(x, decision, batches_per_layout), *_alternatives(x)]


def single_call_numbers(winners: pd.DataFrame) -> list[Number]:
    """From Figure 11's rows (pool, deadline_s, category, instances, share_percent): instances with one winning algorithm, and with ties."""
    tied = winners.category.str.contains("tied")
    alone = winners.loc[~tied].groupby(["pool", "deadline_s"]).share_percent.sum()
    ties = winners.loc[tied & (winners.pool == "generated")].groupby("deadline_s").share_percent.sum()
    total = winners.groupby(["pool", "deadline_s"]).instances.sum()
    source = REACHABLE
    return [
        Number(RESULTS, r"tie for the best single-call result on 89--92\% of these instances", "89--92", span(ties), "generated instances where several algorithms are within 0.01 points of the best single call (job loss)", source),
        Number(APP_RESULTS, r"account for 89--92\% of cases", "89--92", span(ties), "the same", source),
        Number(APP_RESULTS, r"one algorithm wins outright in 46\% of cases at 0.5~s", "46", f"{alone['Max-Cut', .5]:.0f}", "Max-Cut instances with one winner at 0.5 s", source),
        Number(APP_RESULTS, r"and 34\% at 5~s", "34", f"{alone['Max-Cut', 5.]:.0f}", "the same at 5 s", source),
        Number(APP_RESULTS, "For each of 316 Max-Cut and 350 generated instances", "316 Max-Cut and 350", f"{total['Max-Cut', .5]} Max-Cut and {total['generated', .5]}", "instances counted", source)]


def modos_numbers(jobs: pd.DataFrame, references: Mapping[str, tuple[float, float]]) -> list[Number]:
    """jobs: the validation jobs of every reading (model, variant, layout, budget_ms, batch, instance, value)."""
    best, random = ([references[n][k] for n in jobs.instance] for k in (0, 1))
    x = jobs.loc[jobs.budget_ms >= min(DEADLINES)].assign(loss=job_loss(jobs.value, best, random)[jobs.budget_ms >= min(DEADLINES)])
    cells = x.groupby(["model", "variant", "layout", "budget_ms", "batch"]).loss.max().groupby(["model", "variant", "layout", "budget_ms"]).mean()
    means = cells.groupby(["variant", "model"]).mean().groupby("variant").mean()
    lowest, text = str(means.idxmin()), "; ".join(f"{v} {m:.3f}" for v, m in means.items())
    return [Number(APP_RESULTS, "of the readings we tried, this one had the lowest loss on the validation split", "lowest", "lowest" if lowest == "within:share" else f"{lowest} is lowest",
                   f"mean batch loss over the 30 cells, over both predictors: {text}", FROM_STORED + "evidence/modos/validation")]
