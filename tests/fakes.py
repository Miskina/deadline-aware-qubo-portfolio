"""Constructed batches and predictions for the scheduling tests (no data)."""
import numpy as np

from qubo_portfolio.scheduling.problem import RANK, Batch, PossibleProfiles, PredictedValue, Prediction


def batch(rng, jobs=2, devices=2, configurations=2, Bp=100.0, B=None, granularity=None, margins=True):
    """A random batch: each configuration runs on one device (configuration c on device c % devices)."""
    acc = np.zeros((configurations, devices), bool)
    for c in range(configurations):
        acc[c, c % devices] = True
    B = Bp + 10.0 if B is None else B
    return Batch(tuple(f"j{k}" for k in range(jobs)), tuple(f"d{d}" for d in range(devices)), tuple(f"c{c}" for c in range(configurations)),
                 acc, rng.uniform(1, 20, (jobs, configurations)), rng.uniform(0.5, 3, (jobs, configurations)),
                 rng.uniform(1.0, 1.3, (configurations, 2)) if margins else np.ones((configurations, 2)),
                 np.ones(configurations, np.int64) if granularity is None else np.asarray(granularity, np.int64),
                 rng.uniform(0.4, 0.6, jobs), float(B), float(Bp))


class FakeValue(PredictedValue):
    """A predicted value q-hat given at every N = 0 .. end (flat beyond)."""

    def __init__(self, values):
        self.v = np.round(np.asarray(values, float), 10)
        self.end = len(self.v) - 1

    def values(self, upto):
        return self.v[:min(int(upto), self.end) + 1].copy()

    def best(self, upto):
        v = self.v[:min(int(upto), self.end) + 1]
        i = len(v) - 1 - int(np.argmin(v[::-1]))
        return float(v[i]), int(i)


class Profiles(PossibleProfiles):
    """Possible profiles given at every N = 0 .. end: draws[configuration] (L, end + 1, RANK) sorted, flat beyond the end."""

    def __init__(self, weights, draws):
        self.weights, self.draws = np.asarray(weights, float), draws

    def end(self, configuration):
        return self.draws[configuration].shape[1] - 1

    def lowest(self, configuration, Ns):
        D = self.draws[configuration]
        return D[:, np.minimum(np.asarray(Ns, int), D.shape[1] - 1), :RANK]

    def best_single(self, configuration, n):
        D = self.draws[configuration]
        return D[:, :min(int(n), D.shape[1] - 1) + 1, RANK - 1].min(axis=1)


class FakePrediction(Prediction):
    def __init__(self, values=None, profiles=None):
        self._values, self._profiles = values or {}, profiles or {}

    def value(self, job, configuration):
        return self._values[job, configuration]

    def possible_profiles(self, job):
        return self._profiles[job]


def decreasing(rng, length, start=0.6, floor=0.1):
    """A noisy decreasing sequence of `length` values, with plateaus (repeated values) to make ties."""
    v = start - np.cumsum(rng.exponential(0.02, length))
    v = np.maximum(v, floor + rng.uniform(0, 0.05))
    v[rng.random(length) < 0.2] += rng.uniform(0, 0.01)
    return np.round(v, 3)


def profiles_for(rng, b, L=3, end=40):
    """Possible profiles of one job on every configuration of batch b: L profiles, sorted draws decreasing in N."""
    draws = {}
    for conf in b.configurations:
        base = np.stack([decreasing(rng, end + 1) for _ in range(L)])            # (L, end + 1)
        spread = np.sort(rng.uniform(0, 0.05, (L, end + 1, RANK + 2)), axis=2)
        draws[conf] = np.round(base[:, :, None] + spread, 4)
    w = rng.dirichlet(np.ones(L))
    return Profiles(w, draws)
