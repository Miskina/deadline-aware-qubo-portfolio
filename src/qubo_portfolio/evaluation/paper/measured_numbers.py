"""The numbers of the text that come from measurements: the live runs, the isolated decision times, the device check, the reuse of
draws, the energy examples and the oracle's bound."""
from __future__ import annotations

from collections.abc import Mapping
from typing import cast

import pandas as pd

from ... import paths
from ...data.tables import read_exact
from .. import live
from ..results.run import LIVE as RUN_DATE
from .decision_times import excess_ms
from .numbers import APP_RESULTS, APP_SETUP, FROM_STORED, INTRODUCTION, RESULTS, SETUP, Number, span
from .style import DEADLINES

LIVE = "live/{validation,test}, raw/live/2026-12-17"


def with_decisions(live_runs: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per live batch with the decision within the deadline: split, layout, budget_ms, batch, the measured and charged decision
    times, whether the plan is the prepared one, the time past the deadline, and the live and simulated batch losses. live_runs: Inputs.live."""
    out = []
    for split, losses in live_runs.items():
        for file in sorted((paths.RAW / "live" / RUN_DATE["on_clock"] / split).glob("*/decisions.csv")):
            layout, x = file.parent.name.split("__")[-1], read_exact(file)[["batch", "budget_ms", "D_ms", "D_hat_ms", "same"]]
            x["batch"] = x.batch.str.split("|").str[-1].astype(int)
            here = losses.loc[layout].reset_index().rename(columns={"deadline_ms": "budget_ms"})
            both = x.merge(here, on=["batch", "budget_ms"], validate="one_to_one")
            if not len(both) == len(x) == len(here):
                raise ValueError(f"{split}, {layout}: other batches than the live results have")
            out.append(both.assign(split=split, layout=layout))
    return pd.concat(out, ignore_index=True)


def _live_means(L: pd.DataFrame) -> pd.DataFrame:
    """(split, deadline) x (loss_live, loss_sim): mean batch losses, layouts weighted equally."""
    return cast(pd.DataFrame, L.groupby(["split", "budget_ms", "layout"])[["loss_live", "loss_sim"]].mean().groupby(["split", "budget_ms"]).mean())


def live_numbers(L: pd.DataFrame, setup_ms: float) -> list[Number]:
    """L: `with_decisions`; setup_ms: the measured set-up of the only call of the job that lost all its draws."""
    over = excess_ms(L.rename(columns={"D_ms": "D_star_ms"}))
    medians = over.groupby([L.split, L.layout]).median()
    late = {s: live.lateness(g) for s, g in L.groupby("split")}
    share = {B: [t.share[B] for t in late.values()] for B in (500, 5000)}
    relative = 100 * L.late_ms / L.budget_ms
    at, high = L.loc[L.late_ms.idxmax()], L.loc[relative.idxmax()]
    M = _live_means(L)
    apart = (M.loss_live - M.loss_sim).abs().groupby("budget_ms").max()
    lost = L.loc[L.loss_live.idxmax()]
    rest = _live_means(L.drop(index=lost.name)).loc[(lost.split, lost.budget_ms)]
    whole = M.loc[(lost.split, lost.budget_ms)]
    left = lost.budget_ms - lost.D_ms
    far = [B for B in DEADLINES if B >= 1000 and apart[B] >= .01]
    return [
        Number(RESULTS, "Planning took longer than estimated in all 650 live executions", "all 650", f"{'all' if (over > 0).all() else int((over > 0).sum())} {len(L)}", f"live batches whose measured decision is above the charged one (smallest excess {over.min():.1f} ms)", LIVE),
        Number(SETUP, "This gives 650 batch executions across the five deadlines", "650", str(len(L)), "live batches, both splits", LIVE),
        Number(RESULTS, "the median overrun ranged from 18 to 34~ms", "18 to 34", span(medians, dash=" to "), "median of measured - charged decision time per split and layout", LIVE),
        Number(RESULTS, r"from 52--63\% at 0.5~s", "52--63", span(share[500]), "batches past the deadline, layouts weighted equally, per split", LIVE),
        Number(RESULTS, r"to 15--17\% at 5~s", "15--17", span(share[5000]), "the same at 5 s", LIVE),
        Number(RESULTS, "The largest delay was 48~ms at 3~s", "48~ms at 3~s", f"{at.late_ms:.0f}~ms at {at.budget_ms / 1000:g}~s", "largest time past the deadline", LIVE),
        Number(RESULTS, r"the largest delay was 7.79\% at 0.5~s", r"7.79\% at 0.5~s", rf"{relative.max():.2f}\% at {high.budget_ms / 1000:g}~s", "largest delay over its deadline", LIVE),
        Number(RESULTS, "differed by less than 0.01 percentage points on both splits", "less than 0.01", "less than 0.01" if not far else f"not at {far}", f"|live - simulated| mean batch loss from 1 s, largest {max(apart[B] for B in DEADLINES if B >= 1000):.4f}", LIVE),
        Number(RESULTS, "Planning took 200~ms", "200", f"{lost.D_ms:.0f}", f"measured decision time of the batch with the lost job ({lost.batch})", LIVE),
        Number(RESULTS, "leaving about 300~ms for a job", "300", f"{left:.0f}", f"the time left; the set-up of its only call takes {setup_ms:.0f} ms", LIVE),
        Number(RESULTS, r"with a loss of 101.5\%", "101.5", f"{lost.loss_live:.1f}", "batch loss = that job's loss", LIVE),
        Number(RESULTS, r"mean live loss from 2.525\% to 0.276\%", r"2.525\% to 0.276\%", rf"{whole.loss_live:.3f}\% to {rest.loss_live:.3f}\%", "mean live batch loss at 0.5 s on test, with and without that batch", LIVE),
        Number(RESULTS, r"simulated loss from 1.808\% to 0.285\%", r"1.808\% to 0.285\%", rf"{whole.loss_sim:.3f}\% to {rest.loss_sim:.3f}\%", "the same for the simulated loss", LIVE),
        Number(APP_RESULTS, "The same calls were planned in 649 of 650 batches", "649 of 650", f"{int(L.same.sum())} of {len(L)}", "live batches whose plan equals the prepared one", LIVE)]


def decision_numbers(decisions: pd.DataFrame, late: pd.DataFrame, figure_1_ms: float) -> list[Number]:
    """decisions: the chosen policy's isolated decisions; late: `shortened` and `lost` of each when its plan starts at
    the measured time (decision_times.Delayed); figure_1_ms: D-hat of Figure 1's batch."""
    over, charged = excess_ms(decisions) > 0, decisions.groupby("layout").D_hat_ms.median()
    parts = decisions[["features_max_ms", "timing_ms", "predictor_ms"]].assign(planning=decisions.assemble_ms + decisions.solve_ms)
    medians = parts.groupby(decisions.layout).median()
    longest = (medians.idxmax(axis=1) == "timing_ms").all()
    lost, source = int(late.lost.sum()), "run/test/decision_cost"
    return [
        Number(APP_RESULTS, "The largest median decision allowance was 115~ms", "115", f"{charged.max():.0f}", "largest median charged decision time of a layout", source),
        Number(APP_RESULTS, "Predicting call times took the most time in every layout", "every", "every" if longest else "not every", "the part with the largest median", source),
        Number(APP_RESULTS, "Of 1,609 decisions, 995 exceeded their allowance", "1,609 decisions, 995", f"{len(decisions):,} decisions, {int(over.sum())}", "measured decisions, those above the charged time", source),
        Number(APP_RESULTS, "shortened 412 calls", "412", str(int(late.shortened.sum())), "calls read at fewer iterations when the stored plans start late", source + "; main/test"),
        Number(APP_RESULTS, "every job that previously returned a draw still did so", "every", "every" if lost == 0 else f"all but {lost}", "jobs that lost all draws in the same replay", source),
        Number(INTRODUCTION, "from the end of the decision at 45~ms", "45", f"{figure_1_ms:.0f}", "charged decision time of Figure 1's batch", "run/overhead_plan.csv, batch_features.csv")]


def device_numbers(summary: pd.DataFrame, tests: pd.DataFrame, shifts: pd.DataFrame) -> list[Number]:
    """summary, tests: device_check.compare of the check of 6 December and of tabu's; shifts: the stored signed shifts with intervals."""
    other = summary.loc[summary.same_runs_mean < 1]

    def around(low: pd.Series, high: pd.Series, x: float) -> bool:
        return bool(((low <= x) & (high >= x)).all())
    same = summary.loc[summary.same_runs_mean == 1]
    source, moved = "raw/device_checks/{2026-12-06,2026-12-18_tabu}/points.csv.gz", shifts.loc[shifts.run != "reseed"]
    p = tests.loc[tests.index.get_level_values("algorithm").isin(["bsb", "dsb"])].p_holm.min()
    return [
        Number(APP_SETUP, "on 144 problem instances of the training and validation splits", "144", span(summary.instances, dash=" to ") if summary.instances.nunique() > 1 else str(int(summary.instances.iloc[0])), "instances of the check", source),
        Number(APP_SETUP, "lies between 0.91 and 1.05", "0.91 and 1.05", span(other.w1_ratio, 2, " and "), "distance of a device over the distance of a second seed (bSB, dSB)", source),
        Number(APP_SETUP, "bootstrap interval of it contains one", "one", "one" if around(other.w1_ratio_lo, other.w1_ratio_hi, 1) else "not one", "95 % intervals of that ratio", source),
        Number(APP_SETUP, r"(Holm-corrected $p\ge0.56$)", "0.56", f"{p:.2f}", "smallest Holm-corrected p", source),
        Number(APP_SETUP, r"In the median the distance is 5\% of the standard deviation", "5", span(100 * other.w1_over_sd_median) if len({f"{100 * v:.0f}" for v in other.w1_over_sd_median}) > 1 else f"{100 * other.w1_over_sd_median.iloc[0]:.0f}", "median distance over the standard deviation of the reference's draws", source),
        Number(APP_SETUP, "the bootstrap interval of its mean over the problem instances contains zero", "zero", "zero" if around(moved.q01_shift_lo, moved.q01_shift_hi, 0) else "not zero", "signed change of the 11th lowest gap; the stored intervals, not drawn again", FROM_STORED + "raw/device_checks/2026-12-06/bias_summary.csv"),
        Number(APP_SETUP, "(702 for SA, 720 for tabu search)", "702 for SA, 720 for tabu search", ", ".join(f"{int(same.points[k])} for {n}" for k, n in ((("sa", "SA/CPU@strix"), "SA"), (("tabu", "tabu/CPU@strix"), "tabu search")) if k in same.index), "points where every run equals the reference's", source)]


def reuse_numbers(rows: pd.DataFrame, observations: int) -> list[Number]:
    """rows: per setting, partition (seed) and affected observation the batch loss with reused and with separate blocks and d, their
    difference; observations: all test observations."""
    one = rows.loc[rows.setting == "128, rank 2"]
    affected, partitions = len(one.drop_duplicates(["layout", "budget_ms", "batch"])), one.seed.nunique()

    def less(setting: str, over: int, digits: int) -> str:
        d = rows.loc[rows.setting == setting].groupby("seed").d.sum() / over
        return f"{-d.mean():.{digits}f}"
    source = FROM_STORED + "studies/reuse_of_draws/test"
    return [
        Number(APP_SETUP, "In 898 of the 8,045 test observations", "898 of the 8,045", f"{affected} of the {observations:,}", "observations with a profile read more than once at one count", source),
        Number(APP_SETUP, "by 0.0018 percentage points on the affected observations", "0.0018", less("128, rank 2", affected, 4), "reused - separate blocks, mean batch loss, rank 2", source),
        Number(APP_SETUP, "and by 0.00020 points across all observations", "0.00020", less("128, rank 2", observations, 5), "the same over all observations", source),
        Number(APP_SETUP, "averaged over 20 partitions", "20", str(partitions), "partitions", source),
        Number(APP_SETUP, "At rank 11 the overall reduction was 0.00018 points", "0.00018", less("128, rank 11", observations, 5), "the same at rank 11", source)]


def energy_numbers(examples: pd.DataFrame) -> list[Number]:
    pair, source = ["g000418", "g001249"], "raw/live/2026-12-16/test"
    return [
        Number(APP_RESULTS, "energies fall by 404 and 21,696 units", "404 and 21,696", " and ".join(f"{examples.gain_11[j]:,.0f}" for j in pair), "static - local search, 11th lowest energy (jobs)", source),
        Number(APP_RESULTS, r"are both close to $0.0005$", "0.0005", " and ".join(sorted({f"{examples.gap_gain_11[j]:.4f}" for j in pair})), "the same over C_Q", source)]


def oracle_numbers(oracle: pd.DataFrame) -> list[Number]:
    """Inputs.oracle: loss, bound, stopped."""
    done, apart = oracle.loc[oracle.stopped == 0], float((oracle.loss - oracle.bound).max())
    source = "oracle/test"
    return [
        Number(APP_SETUP, "All 8,045 cases", "8,045", f"{len(done):,}" if len(done) == len(oracle) else f"{len(done):,} of {len(oracle):,}", "batches solved within the time limit", source),
        Number(APP_SETUP, "the feasible loss and the lower bound was at most $10^{-6}$ percentage points", "10^{-6}", "10^{-6}" if apart <= 1e-6 * (1 + 1e-9) else f"{apart:.3g}", f"largest loss - bound: {apart:.9g}", source)]


def family_numbers(jobs: pd.DataFrame, deadline_ms: int = 500) -> list[Number]:
    """jobs: the chosen method's job rows; the batches are the same at every deadline."""
    several = jobs.loc[jobs.deadline_ms == deadline_ms].groupby(["layout", "batch"]).family.nunique() > 1
    return [Number(APP_RESULTS, r"Since 98\% of batches contain several families", "98", f"{100 * several.mean():.0f}", "layout-batch observations with jobs of more than one family", "datasets/instances.json, batches.json")]

