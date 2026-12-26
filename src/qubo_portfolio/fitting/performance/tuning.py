"""The predictors' hyperparameters, by three-fold cross-validation on the training instances.

A trial predicts every held-out instance from the other two folds: per configuration and deadline the 11th-lowest gap at the count that
fits by the predicted call times. The configuration with the lowest prediction is chosen, and the trial's regret at a deadline is the mean
over the instances of (true gap of the chosen configuration - lowest true gap), the truth read at the count that fits by the measured
call times. This is the loss of one instance on one configuration, in gap units: neither the job loss nor the batch loss of the paper.
The trial with the best mean rank over the deadlines is taken.

    python -m qubo_portfolio.fitting.performance.tuning FOLDER [--timing-models ROOT] [--features FOLDER] [--threads 4]

writes forest.csv and knn.csv (one row per trial) and settings.json, which fit.py takes."""
import argparse
import dataclasses
import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from scipy.stats import rankdata

from ... import paths
from ...data import portfolio
from ...evaluation.experiment import provenance
from ...evaluation.results.validation import DEADLINES
from ...prediction.performance import NearestNeighbours, Standardiser, TrainingProfiles
from .. import call_times
from . import folds, targets, training_set
from .fit import Settings
from .forest import Grower

NEIGHBOURS = (1, 2, 3, 5, 7, 10, 15, 20, 30, 50)
FOREST_TRIALS = 25
TREES, LEAF_SIZE = (100, 400, 50), (1, 20)     # lowest, highest (and step)

Regret = np.ndarray                            # one value per deadline


@dataclass(frozen=True, eq=False)
class Fold:
    """What a trial trains on and what it predicts. curves: per configuration (training instances, held-out instances, deadlines)."""
    train: np.ndarray
    x: np.ndarray
    held_out: np.ndarray
    queries: np.ndarray
    curves: list[np.ndarray]


def counts(F: np.ndarray, s: np.ndarray) -> np.ndarray:
    """(instances, configurations, deadlines): the iterations that fit."""
    return np.floor(np.maximum((np.array(DEADLINES, float) - F[..., None]) / s[..., None], 0))


class Validation:
    """The folds, their training curves and the truth, read once for all trials."""

    def __init__(self, timing_models: Path, workers: int, features: Path | None = None) -> None:
        self.data = data = training_set.load(features)
        configurations = portfolio.configurations()
        sets = [s for s, _ in configurations.values()]
        F_hat, s_hat, F, s = call_times.of_training(data.names, data.pools, list(configurations), timing_models, features)
        planned, possible = counts(F_hat, s_hat), counts(F, s)
        profiles = TrainingProfiles.load(data.names, workers=workers)
        true = np.stack([[profiles.value(a, i, possible[i, c]) for c, a in enumerate(sets)] for i in range(len(data.names))])
        fold = folds.folds(data.pools, folds.graph_groups(data.names))
        self.folds = []
        for f in range(fold.max() + 1):
            train, held_out = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            standardiser = Standardiser.fit(data.features.iloc[train])
            curves = [np.stack([profiles.value(a, j, planned[held_out, c]) for j in train]) for c, a in enumerate(sets)]
            self.folds.append(Fold(train, standardiser(data.features.iloc[train]), held_out, standardiser(data.features.iloc[held_out]), curves))
        self.true = [true[f.held_out] for f in self.folds]

    def regret(self, weights: Callable[[int], np.ndarray]) -> Regret:
        """The regret of a trial, given its weights in every fold (held-out instances, training instances)."""
        lost = [chosen_regret(predicted(weights(i), f.curves), true) for i, (f, true) in enumerate(zip(self.folds, self.true))]
        return pd.DataFrame(np.concatenate(lost)).groupby(lambda _: 0).mean().to_numpy()[0]   # pandas' compensated sum, as the run


def predicted(W: np.ndarray, curves: list[np.ndarray]) -> np.ndarray:
    """(queries, configurations, deadlines): the weighted mean of the training curves."""
    used = np.flatnonzero((W != 0).any(axis=0))
    return np.stack([np.einsum("qj,jqb->qb", W[:, used], c[used]) for c in curves], axis=1)


def chosen_regret(prediction: np.ndarray, true: np.ndarray) -> np.ndarray:
    """(queries, deadlines): the true gap of the configuration with the lowest prediction, less the lowest true gap."""
    choice = prediction.argmin(axis=1)
    return np.take_along_axis(true, choice[:, None], axis=1)[:, 0] - true.min(axis=1)


def tune_neighbours(validation: Validation) -> pd.DataFrame:
    regrets = [validation.regret(lambda i, k=k: NearestNeighbours(validation.folds[i].x, k).weights(validation.folds[i].queries)) for k in NEIGHBOURS]
    return table([{"k": k} for k in NEIGHBOURS], regrets)


def tune_forest(validation: Validation, y: np.ndarray, seed: int, threads: int) -> pd.DataFrame:
    """Optuna's sampler proposes a trial from the regrets of the earlier ones, one objective per deadline. Trees already grown for a leaf
    size are used again by later trials."""
    @cache
    def grower(fold: int, leaf_size: int) -> Grower:
        f = validation.folds[fold]
        return Grower(f.x, y[f.train], leaf_size, seed, threads)

    @cache
    def regret(trees: int, leaf_size: int) -> Regret:
        return validation.regret(lambda i: grower(i, leaf_size).forest(trees).weights(validation.folds[i].queries))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(directions=["minimize"] * len(DEADLINES), sampler=optuna.samplers.TPESampler(seed=seed))
    settings, regrets = [], []
    for number in range(FOREST_TRIALS):
        t0, trial = time.perf_counter(), study.ask()
        chosen = {"trees": trial.suggest_int("n_estimators", *TREES[:2], step=TREES[2]), "leaf_size": trial.suggest_int("min_samples_leaf", *LEAF_SIZE)}
        found = regret(**chosen)
        study.tell(trial, found.tolist())
        settings.append(chosen)
        regrets.append(found)
        print(f"  trial {number}: {chosen}, {time.perf_counter() - t0:.0f} s", flush=True)
    return table(settings, regrets)


def table(settings: list[dict[str, int]], regrets: list[Regret]) -> pd.DataFrame:
    """One row per trial: its settings, its regret at every deadline and their mean rank (equal regrets share a rank)."""
    out = pd.DataFrame(settings).assign(**{f"regret_{B}": r for B, r in zip(DEADLINES, np.transpose(regrets))})
    return out.assign(mean_rank=rankdata(np.array(regrets), axis=0).sum(axis=1) / len(DEADLINES))


def choose(trials: pd.DataFrame, cheaper: Mapping[str, bool]) -> pd.Series:
    """The trial with the best mean rank; ties go to the cheaper one ({setting: whether lower is cheaper}), then to the earlier."""
    order = trials.sort_values(["mean_rank", *cheaper], ascending=[True, *cheaper.values()], kind="stable")
    return order.iloc[0]


def tune(timing_models: Path, threads: int, features: Path | None = None) -> tuple[dict[str, pd.DataFrame], Settings]:
    paper = Settings()
    validation = Validation(timing_models, threads, features)
    knn = tune_neighbours(validation)
    y = targets.load(validation.data.pools, validation.data.names, threads)
    forest = tune_forest(validation, y, paper.seed, threads)
    best, k = choose(forest, {"trees": True, "leaf_size": False}), choose(knn, {"k": True}).k
    return {"forest": forest, "knn": knn}, Settings(int(best.trees), int(best.leaf_size), int(k), paper.seed)


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("folder", type=Path)
    a.add_argument("--timing-models", type=Path, default=paths.TIMING_MODELS)
    a.add_argument("--features", type=Path, default=paths.FEATURES, help="a folder of qubo_portfolio.features.tables; default: the stored one")
    a.add_argument("--threads", type=int, default=4)
    args = a.parse_args()
    if args.folder.exists():
        raise SystemExit(f"{args.folder} exists; a tuning never overwrites")
    reads = provenance.Reads()
    trials, settings = tune(args.timing_models, args.threads, args.features)
    files = {f"{name}.csv": t.to_csv(index_label="trial", float_format="%.17g") for name, t in trials.items()}
    files["settings.json"] = json.dumps(dataclasses.asdict(settings), indent=1) + "\n"
    provenance.write_files(args.folder, files, reads.record() | {"threads": args.threads})
    print(f"chosen: {settings}")


if __name__ == "__main__":
    main()
