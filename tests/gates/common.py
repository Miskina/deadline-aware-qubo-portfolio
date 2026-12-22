"""Shared reading of the paper's stored run for the gates (data/results/run, report_20261216): batches, the stored files, and the
truth (stored profiles and measured timing) the simulation reads. Gate code: it reads the run's own files directly.

The planners' inputs are made by this repository's prediction (Part 3): predicted timing (prediction.timing.run_predict), margins
(prediction.timing.load_margins), B' (prediction.decision_time), and the predictions of the forest and the kNN (prediction.performance); gates 1-5 of Part 3 show them
equal to the run's."""
import csv
import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

from qubo_portfolio import gap, paths
from qubo_portfolio.data import datasets, portfolio, profiles
from qubo_portfolio.prediction import performance, timing
from qubo_portfolio.prediction.decision_time import DecisionTimes
from qubo_portfolio.prediction.performance.training_mean import training_mean
from qubo_portfolio.scheduling.problem import RANK, Batch

REPO, DATA, RUN = paths.REPO, paths.DATA, paths.RUN
SPLITS = {"validation": "valid", "test": "test"}     # folder name -> the name inside the stored files
ARRIVAL = "lgbm_huber_arrival"
WORKERS = int(os.environ.get("GATE_WORKERS", 6))


def read_csv(path, **kw):
    return pd.read_csv(path, float_precision="round_trip", **kw)


def protocol():
    return json.loads((RUN / "protocol.json").read_text())


class Run:
    """The stored run of one split: its instances, batches, timing (planned: lgbm_huber, measured: M), margins and B'."""

    def __init__(self, split):
        self.split, self.tag = split, SPLITS[split]
        p = protocol()
        self.configurations = list(portfolio.configurations())
        if self.configurations != list(p["configurations"]):
            raise SystemExit("the portfolio's configuration order is not the run's")
        self.profile_set = {c: s for c, (s, _) in portfolio.configurations().items()}
        self.layouts = portfolio.layouts()
        models = timing.load_models()
        self.margins = timing.margin_table(timing.load_margins(), self.configurations)
        self.granularity = portfolio.granularity()
        self.names = (RUN / split / "instances.txt").read_text().split()
        self.position = {n: i for i, n in enumerate(self.names)}
        master = datasets.instances()
        self.pool = {n: master[n]["pool"] for n in self.names}
        self.F_hat, self.s_hat = timing.run_predict(models, self.configurations, self.names, [self.pool[n] for n in self.names])
        self.F, self.s = self._timing(read_csv(RUN / split / "estimates/estimates.csv"), "M")   # measured
        plan = read_csv(RUN / "batch_plan.csv")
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
        jobs = self.batches[(len(self.layouts[layout]), b)]
        rows = [self.position[n] for n in jobs]
        return Batch(tuple(jobs), self.layouts[layout], tuple(self.configurations), portfolio.accepts(layout),
                     self.F_hat[rows], self.s_hat[rows], self.margins, self.granularity, self.v0[rows], float(B), float(planning_ms))

    def measured(self, batch):
        from qubo_portfolio.execution.simulate import Measured
        rows = [self.position[n] for n in batch.jobs]
        return Measured(self.F[rows], self.s[rows])


WEIGHTING = {"et_q_plain": (performance.Forest, performance.FOREST_TOP), "knn_euclid": (performance.NearestNeighbours, None)}


def predictions(run, models=tuple(WEIGHTING), uniform_weights=False):
    """{model: prediction} of the run's predictors (stored names) for the split's instances, from the converted models and the
    training profiles (their slope changes computed here, before any worker forks). `best_single` is the run's training mean
    (`performance.training_mean.training_mean`: water-filling's values and the local search's one possible profile); with uniform_weights
    the uniform weighting through `performance.predict` (TrainingMean), the run's point values of the one-call baselines
    (`arrival_predict`), which is not water-filling's training mean (docs/DEPARTURES.md G4)."""
    train = performance.load_train()
    training = performance.TrainingProfiles.load(train, workers=WORKERS)
    for s in sorted(set(run.profile_set.values())):
        training.slopes(s)
    weighting = {m: (w(), k) for m, (w, k) in WEIGHTING.items()}
    if uniform_weights:
        weighting["best_single"] = (performance.TrainingMean(len(train)), None)
    x = None
    out = {}
    for m in models:
        if m == "best_single" and not uniform_weights:
            out[m] = training_mean(training, run.profile_set)
            continue
        if x is None:
            x = performance.load_standardiser()(performance.quality_features(run.names, [run.pool[n] for n in run.names]))
        w, k = weighting[m]
        out[m] = performance.predict(w, x, run.names, training, run.profile_set, k)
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

    def __init__(self, run):
        self.run = run
        sets = sorted(set(run.profile_set.values()))
        items = [(run.pool[n], n, sets) for n in run.names]
        with ProcessPoolExecutor(WORKERS) as ex:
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


def references(run):
    """{instance: (g*, g_rand)} of the reported loss; `run` needs only `names` and `pool` ({instance: pool})."""
    with ProcessPoolExecutor(WORKERS) as ex:
        return {n: (b, r) for n, b, r in ex.map(_references, [(run.pool[n], n) for n in run.names], chunksize=8)}


def exported_losses(split_tag):
    """{(method, layout, deadline_s string, batch): loss string} of data/results/numbers/batches.csv.gz (written with %.8g)."""
    out = {}
    with gzip.open(paths.EXPORTED_BATCHES, "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] == split_tag:
                out[(r["method"], r["layout"], r["deadline_s"], int(r["batch"]))] = r["loss"]
    return out


def deadline_s(B):
    return f"{B / 1000:g}"


def as_exported(x):
    """A loss as numbers/batches.csv.gz writes it (pandas float_format %.8g)."""
    return "%.8g" % x
