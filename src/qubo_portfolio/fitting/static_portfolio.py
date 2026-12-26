"""Training batches. Choosing the static portfolio's recipe on training batches (paper, Sec. 5 "Baselines"): per layout and
deadline the recipe with the lowest mean batch loss, every batch planned on the predicted call times of its training instances
and executed on their measured times and own stored profiles.

    python -m qubo_portfolio.fitting.static_portfolio results/paper_full/models/static_portfolio --timing-models results/paper_full/models/timing

writes recipes.csv (the chosen ones) and means.csv (every recipe's mean batch loss)."""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from .. import gap, paths
from ..data import batches as batch_lists
from ..data import datasets, feature_times, portfolio, profiles
from ..data.tables import read_exact
from ..execution import simulate
from ..prediction import timing
from ..prediction.performance import TrainingProfiles, load_train
from ..scheduling.baselines.static import Recipe, StaticPortfolio, recipes
from ..scheduling.problem import Batch
from ..scheduling.sequencing import LaunchOrder
from . import call_times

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


def load_run_jobs(workers: int = 4, models: Path = paths.TIMING_MODELS, features: Path | None = None) -> TrainingJobs:
    """The run's training instances. REPRODUCTION ONLY through timing.run_predict (the timing models' inputs as the run built
    them); the measured times are the rows the timing models were fitted on."""
    names, configurations = load_train(), list(portfolio.configurations())
    master = datasets.instances()
    pools = [master[n]["pool"] for n in names]
    F_hat, s_hat, F, s = call_times.of_training(names, pools, configurations, models, features)
    with ProcessPoolExecutor(workers) as ex:
        references = np.array(list(ex.map(_references, list(zip(pools, names)), chunksize=16)))
    return TrainingJobs(tuple(names), tuple(configurations), F_hat, s_hat, F, s,
                        np.array([gap.zero_value(p, n) for p, n in zip(pools, names)]), feature_times.feature_ms(names),
                        references[:, 0], references[:, 1], TrainingProfiles.load(names, workers=workers),
                        timing.margin_table(timing.load_margins(models), configurations))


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
        """The batch loss of the recipe: planned, launched and cut like every plan."""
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


_tuning: Tuning   # set before the processes are forked, which inherit it


def _task(task: tuple[str, float, dict[int, Sequence[str]]]) -> pd.DataFrame:
    return _tuning.losses(*task)


def tune(tuning: Tuning, deadlines: Sequence[float], workers: int = 4, first: int | None = None, jobs_per_device: int = 1,
         layouts: Sequence[str] | None = None, chunk: int = 60) -> pd.DataFrame:
    """The mean loss of every recipe on the training batches (of each size only the `first`), per layout (all by default) and deadline."""
    global _tuning
    _tuning = tuning
    tasks = []
    for layout in layouts or tuning.layouts:
        members = list(enumerate(batch_lists.stored("training_batches", "train", jobs_per_device * len(tuning.layouts[layout]))))[:first]
        tasks += [(layout, B, dict(members[a:a + chunk])) for B in deadlines for a in range(0, len(members), chunk)]
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
        return mean_losses(pd.concat(pool.map(_task, tasks), ignore_index=True))


def main() -> None:
    from ..evaluation import double_load
    from ..evaluation.experiment import provenance
    from ..evaluation.results.validation import DEADLINES
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("folder", type=Path)
    a.add_argument("--timing-models", type=Path, default=paths.TIMING_MODELS)
    a.add_argument("--features", type=Path, default=paths.FEATURES, help="a folder of qubo_portfolio.features.tables; default: the stored one")
    a.add_argument("--jobs-per-device", type=int, choices=(1, double_load.FACTOR), default=1, help="2: for the study with twice as many jobs")
    a.add_argument("--workers", type=int, default=4)
    args = a.parse_args()
    reads = provenance.Reads()
    timing_ms, layouts = timing_call_ms(), None
    if args.jobs_per_device > 1:   # the decision times measured at this batch size, for that study's layouts
        decision, layouts = double_load.decision_ms(read_exact(paths.DOUBLE_LOAD / "decision_time/charge.csv")), double_load.LAYOUTS
        timing_ms = {x: decision[double_load.STATIC, x] for x in layouts}
    means = tune(Tuning(load_run_jobs(args.workers, args.timing_models, args.features), timing_ms), DEADLINES, args.workers, jobs_per_device=args.jobs_per_device, layouts=layouts)
    provenance.write_files(args.folder, {"recipes.csv": choose(means).to_csv(index=False, float_format="%.17g"),
                                         "means.csv": means.to_csv(index=False, float_format="%.17g")}, reads.record())


if __name__ == "__main__":
    main()
