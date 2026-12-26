"""What a simulated experiment reads (from the paper's run, report_20261216): the batches, what the planners are given, and the truth
they never see.

The planners' inputs are made by this repository's prediction: predicted times and margins, B' (the decision times are the run's
measured ones), and the predictions of the forest, the kNN and the training mean. The truth is the measured times and the stored
profiles."""
import json
from collections.abc import Iterable, Mapping
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from ... import gap, paths
from ...data import datasets, portfolio, profiles
from ...data.tables import read_exact
from ...execution.simulate import Measured
from ...paths import RUN
from ...prediction import performance, timing
from ...prediction.decision_time import DecisionTimes
from ...prediction.performance.training_mean import training_mean
from ...prediction.point import RunPointValues
from ...scheduling.problem import RANK, Batch

SPLITS = {"validation": "valid", "test": "test"}     # folder name -> the name inside the stored files
WORKERS = 4


class StoredRun:
    """The stored run of one split: its instances, batches, timing (planned: lgbm_huber, measured: M), margins and B'. `models`: the
    folder of the models to plan with (timing/ and performance/); `features`: the folder of the computed features they read."""

    def __init__(self, split: str, models: Path = paths.MODELS, features: Path = paths.FEATURES) -> None:
        self.split, self.tag, self.models, self.features = split, SPLITS[split], models, features
        p = json.loads((RUN / "protocol.json").read_text())
        self.budgets = p["budgets_ms"]
        self.configurations = list(portfolio.configurations())
        if self.configurations != list(p["configurations"]):
            raise SystemExit("the portfolio's configuration order is not the run's")
        self.profile_set = {c: s for c, (s, _) in portfolio.configurations().items()}
        self.layouts = portfolio.layouts()
        call_times = timing.load_models(models / "timing")
        self.margins = timing.margin_table(timing.load_margins(models / "timing"), self.configurations)
        self.granularity = portfolio.granularity()
        self.names = (RUN / split / "instances.txt").read_text().split()
        self.position = {n: i for i, n in enumerate(self.names)}
        master = datasets.instances()
        self.pool = {n: master[n]["pool"] for n in self.names}
        self.F_hat, self.s_hat = timing.run_predict(call_times, self.configurations, self.names, [self.pool[n] for n in self.names], features=features)
        self.F, self.s = self._timing(read_exact(RUN / split / "estimates/estimates.csv"), "M")   # measured
        plan: Any = read_exact(RUN / "batch_plan.csv")
        plan = plan[plan.split == self.tag].sort_values(["k", "batch", "position"])
        self.batches = {(int(k), int(b)): list(g.instance) for (k, b), g in plan.groupby(["k", "batch"])}
        self.decision = DecisionTimes(RUN)
        self.v0 = np.array([gap.zero_value(self.pool[n], n) for n in self.names])

    def _timing(self, est, arm):
        w = est[est.arm == arm].pivot(index="instance", columns="configuration").loc[self.names]
        return w.F_hat_ms[self.configurations].to_numpy(), w.s_hat_ms[self.configurations].to_numpy()

    def planning_ms(self, B, model, policy, layout, batch):
        """B' = B - (the policy's measured decision ms on the layout) - (the batch's slowest feature extraction)."""
        return self.decision.planning_ms(B, layout, model, policy, self.tag, len(self.layouts[layout]), batch)

    def batch(self, layout, B, b, planning_ms):
        return self.batch_of(layout, self.batches[(len(self.layouts[layout]), b)], B, planning_ms)

    def batch_of(self, layout, jobs, B, planning_ms):
        """These jobs on the layout, as a planner sees them."""
        rows = [self.position[n] for n in jobs]
        return Batch(tuple(jobs), self.layouts[layout], tuple(self.configurations), portfolio.accepts(layout),
                     self.F_hat[rows], self.s_hat[rows], self.margins, self.granularity, self.v0[rows], float(B), float(planning_ms))

    def measured(self, batch):
        rows = [self.position[n] for n in batch.jobs]
        return Measured(self.F[rows], self.s[rows])


WEIGHTING = {"et_q_plain": (performance.Forest.load, performance.FOREST_TOP), "knn_euclid": (performance.NearestNeighbours.load, None)}


def predictions(run, models=tuple(WEIGHTING), uniform_weights=False, workers=WORKERS, training=None):
    """{model: prediction} of the run's predictors (stored names) for the split's instances, from the converted models and the
    training profiles (their slope changes computed here, before any worker forks). `best_single` is the run's training mean
    (`performance.training_mean.training_mean`: water-filling's values and the local search's one possible profile); with uniform_weights
    the uniform weighting through `performance.predict` (TrainingMean), the run's point values of the one-call baselines
    (`arrival_predict`), which is not water-filling's training mean. `training`: the training profiles, if already read."""
    root = run.models / "performance"
    train = performance.load_train(root)
    if training is None:
        training = performance.TrainingProfiles.load(train, workers=workers)
        for s in sorted(set(run.profile_set.values())):
            training.slopes(s)
    weighting = {m: (w(root), k) for m, (w, k) in WEIGHTING.items()}
    if uniform_weights:
        weighting["best_single"] = (performance.TrainingMean(len(train)), None)
    x = None
    out = {}
    for m in models:
        if m == "best_single" and not uniform_weights:
            out[m] = training_mean(training, run.profile_set)
            continue
        if x is None:
            x = performance.load_standardiser(root)(performance.quality_features(run.names, [run.pool[n] for n in run.names], features=run.features))
        w, k = weighting[m]
        out[m] = performance.predict(w, x, run.names, training, run.profile_set, k)
    return out


def single_values(predictions: Mapping[str, performance.ProfilePrediction], batches: Mapping[str, Iterable[Batch]]) -> dict[str, RunPointValues]:
    """{model: the predictions as single values, of the longest call that fits}, computed for these batches (each with the B' of the
    planner that will read them) now, before any worker forks."""
    out = {m: RunPointValues(p) for m, p in predictions.items()}
    for m, values in out.items():
        values.prepare(r for batch in batches[m] for r in values.requests(batch))
    return out


def _load_lowest(item):
    pool, name, sets = item
    out = {}
    for s in sets:
        p = profiles.load(pool, s, name, lowest=RANK)
        out[s] = p
    return name, out


class Truth:
    """The stored profiles of the run's instances, the RANK lowest runs per row, read in two orders:
    gap_first: the gap of the sorted energies, then read at N (the order of the local search's inputs and of the copies' values);
    energy_first: the sorted energies read at N, then the gap (the order of the build's 11th-lowest column, the one-call values)."""

    def __init__(self, run, workers=WORKERS):
        self.run = run
        sets = sorted(set(run.profile_set.values()))
        items = [(run.pool[n], n, sets) for n in run.names]
        with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as ex:
            self.energy = dict(ex.map(_load_lowest, items, chunksize=16))
        self.bounds = {n: gap.bound(run.pool[n], n) for n in run.names}
        self.gaps = {n: {s: p.map(lambda E, b=self.bounds[n]: gap.gap(E, *b)) for s, p in d.items()} for n, d in self.energy.items()}

    def reader(self, batch, order):
        set_of = self.run.profile_set

        def gap_first(j, configuration, N):
            return profiles.at(self.gaps[batch.jobs[j]][set_of[configuration]], N)

        def energy_first(j, configuration, N):
            name = batch.jobs[j]
            return gap.gap(profiles.at(self.energy[name][set_of[configuration]], N), *self.bounds[name])
        return gap_first if order == "gap_first" else energy_first


def _references(item):
    pool, name = item
    return name, gap.best_value(pool, name), gap.random_value(pool, name)


def references(pools, workers=WORKERS):
    """{instance: (g*, g_rand)} of the reported loss, for the instances of {instance: pool}. g* is the best value of any stored profile."""
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as ex:
        return {n: (b, r) for n, b, r in ex.map(_references, [(pool, n) for n, pool in pools.items()], chunksize=8)}
