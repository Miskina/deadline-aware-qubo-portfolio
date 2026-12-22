"""Choosing the static portfolio's recipe on training batches (paper, Sec. 5 "Baselines"; design note 19): per layout and
deadline the recipe with the lowest mean batch loss, every batch planned on the predicted call times of its training instances
and executed on their measured times and own stored profiles."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .. import gap, paths
from ..data import datasets, feature_times, portfolio, profiles
from ..data.tables import read_exact
from ..execution import simulate
from ..prediction import timing
from ..prediction.performance import TrainingProfiles, load_train
from ..prediction.timing import training_data
from ..prediction.timing.fit import RUN_FITS
from ..scheduling.baselines.static import Recipe, StaticPortfolio, recipes
from ..scheduling.problem import Batch
from ..scheduling.sequencing import LaunchOrder

COLUMNS = ["layout", "budget_ms", "recipe", "batch", "loss"]
CELL = ["layout", "budget_ms"]


def timing_call_ms(run: Path = paths.RUN) -> dict[str, float]:
    """{layout: ms}: the measured prediction of a batch's call times, the only planning step the static portfolio is charged
    besides the batch's slowest feature extraction."""
    t = read_exact(run / "overhead_plan.csv")
    t = t[(t.model == "best_single") & (t.policy == "minmax_wf")]
    return {str(layout): float(ms) for layout, ms in zip(t.layout, t.timing_ms)}


def planning_ms(B: float, timing_ms: float, features_ms: float) -> float:
    """B' = B - (timing call + slowest feature extraction); the charges are added first, as the run did."""
    return B - (timing_ms + features_ms)


def caps(training: TrainingProfiles, profile_set: Mapping[str, str]) -> dict[str, int]:
    """{configuration: the last count of the longest training profile of its algorithm}."""
    longest = {s: max(p.end for p in ps) for s, ps in training.energy.items()}
    return {c: longest[s] for c, s in profile_set.items()}


@dataclass(frozen=True, eq=False)
class TrainingJobs:
    """The training instances as jobs, one row per name: predicted and measured call times (instances, configurations), the zero
    assignment's gap, the feature extraction time, the reported loss's g* and g_rand, and the stored profiles."""
    names: tuple[str, ...]
    configurations: tuple[str, ...]
    F_hat: np.ndarray
    s_hat: np.ndarray
    F: np.ndarray
    s: np.ndarray
    zero_values: np.ndarray
    feature_ms: np.ndarray
    best: np.ndarray
    random: np.ndarray
    training: TrainingProfiles
    margins: np.ndarray


def _references(item: tuple[str, str]) -> tuple[float, float]:
    return gap.best_value(*item), gap.random_value(*item)


def load_run_jobs(workers: int = 4) -> TrainingJobs:
    """The run's training instances. REPRODUCTION ONLY through timing.run_predict (the timing models' inputs as the run built
    them); the measured times are the rows the timing models were fitted on."""
    names, configurations = load_train(), list(portfolio.configurations())
    master = datasets.instances()
    pools = [master[n]["pool"] for n in names]
    F_hat, s_hat = timing.run_predict(timing.load_models(), configurations, names, pools)
    F, s = np.full_like(F_hat, np.nan), np.full_like(s_hat, np.nan)
    for fit in RUN_FITS:
        rows = training_data.training_rows(fit.description, fit.measured_as, "train", fit.steps, production_only=True)
        rows = rows.set_index("instance", verify_integrity=True).loc[list(names)]
        c = configurations.index(fit.configuration)
        F[:, c], s[:, c] = rows.F_ms.to_numpy(float), rows.s_ms.to_numpy(float)
    with ProcessPoolExecutor(workers) as ex:
        references = np.array(list(ex.map(_references, list(zip(pools, names)), chunksize=16)))
    return TrainingJobs(tuple(names), tuple(configurations), F_hat, s_hat, F, s,
                        np.array([gap.zero_value(p, n) for p, n in zip(pools, names)]), feature_times.feature_ms(names),
                        references[:, 0], references[:, 1], TrainingProfiles.load(names, workers=workers),
                        timing.margin_table(timing.load_margins(), configurations))


class Tuning:
    """The batch losses of recipes on training batches."""

    def __init__(self, jobs: TrainingJobs, timing_ms: Mapping[str, float]) -> None:
        self.jobs, self.timing_ms = jobs, timing_ms
        self.layouts, self.granularity = portfolio.layouts(), portfolio.granularity()
        self.profile_set = {c: s for c, (s, _) in portfolio.configurations().items()}
        self.device_type = {c: t for c, (_, t) in portfolio.configurations().items()}
        self.caps = caps(jobs.training, self.profile_set)
        self.row = {n: i for i, n in enumerate(jobs.names)}

    def batch(self, layout: str, B: float, members: Sequence[str]) -> Batch:
        """The batch as the planner sees it at deadline B, with B' after the static portfolio's charge."""
        rows, x = [self.row[n] for n in members], self.jobs
        Bp = planning_ms(B, self.timing_ms[layout], float(np.max(x.feature_ms[rows])))
        return Batch(tuple(members), self.layouts[layout], x.configurations, portfolio.accepts(layout), x.F_hat[rows],
                     x.s_hat[rows], x.margins, self.granularity, x.zero_values[rows], B, Bp)

    def loss(self, batch: Batch, recipe: Recipe) -> float:
        """The batch loss of the recipe, unclipped: planned, launched and cut like every plan."""
        rows, x = [self.row[n] for n in batch.jobs], self.jobs

        def read(j: int, configuration: str, N: int) -> np.ndarray:
            return profiles.at(x.training.gaps[self.profile_set[configuration]][rows[j]], N)
        plan = StaticPortfolio(recipe, self.caps).plan(batch).plan
        done = simulate.run(LaunchOrder().schedule(plan, batch), batch, simulate.Measured(x.F[rows], x.s[rows]))
        reported = simulate.values(done, batch, read)
        return gap.batch_loss(gap.loss([reported[n] for n in batch.jobs], x.best[rows], x.random[rows]))

    def losses(self, layout: str, B: float, batches: Mapping[int, Sequence[str]]) -> pd.DataFrame:
        """One row per batch (number: members) and recipe of the layout (COLUMNS)."""
        tried = recipes(self.layouts[layout], self.device_type)
        out = []
        for number, members in batches.items():
            batch = self.batch(layout, B, members)
            out += [(layout, B, r.name, number, self.loss(batch, r)) for r in tried]
        return pd.DataFrame(out, columns=pd.Index(COLUMNS))


def mean_losses(losses: pd.DataFrame) -> pd.DataFrame:
    """The mean loss of every recipe per layout and deadline, in the order the rows first appear (pandas' compensated mean, as the
    run took it)."""
    return losses.groupby([*CELL, "recipe"], sort=False).loss.mean().reset_index()


def choose(means: pd.DataFrame) -> pd.DataFrame:
    """Per layout and deadline the row of the lowest mean loss; equal means go to the alphabetically first recipe."""
    return means.sort_values([*CELL, "loss", "recipe"]).groupby(CELL).head(1).reset_index(drop=True)
