"""The weights of a predictor (paper, Sec. 4.2): every query instance gets weights over the training instances (rows summing
to 1), from its QUBO features (qf-v1-S1-noG5, 74 columns) standardised with the training mean and standard deviation.
    Forest            leaf co-membership averaged over 100 extra-trees (in each tree, 1 / |leaf| on the training instances that
                      share the query's leaf); the trees stored as plain arrays, a query routed with x[f] <= threshold in float32
    NearestNeighbours 1 / k on the k = 7 nearest training instances in the standardised features (Euclidean; ties to the earlier
                      training instance)
    TrainingMean      uniform (the stored files call it best_single)
`top_k` keeps each row's k largest weights, renormalised: the forest hands its 15 largest to the local search.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt
import pandas as pd

from ... import paths

FOREST_TOP = 15       # the forest hands its 15 largest weights to the local search


@dataclass(frozen=True)
class Standardiser:
    columns: tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray

    def __call__(self, features: pd.DataFrame) -> np.ndarray:
        """(rows, columns) z-scores of a DataFrame of features."""
        return ((features[list(self.columns)].to_numpy(float) - self.mean) / self.std)


class Weighting(Protocol):
    def weights(self, x: np.ndarray) -> np.ndarray: ...   # (queries, training), rows summing to 1, for standardised features x


class Forest(Weighting):
    """Leaf co-membership of an extra-trees forest stored as arrays: per tree the training instances' leaves and in-bag counts."""

    def __init__(self, root: Path = paths.PERFORMANCE_MODELS) -> None:
        z = np.load(root / "forest.npz")
        self.feature, self.threshold = z["feature"].astype(np.int64), z["threshold"]
        self.left, self.right, self.offsets = z["left"].astype(np.int64), z["right"].astype(np.int64), z["offsets"]
        self.train_leaves, self.counts = z["train_leaves"], z["counts"]

    def tree(self, t: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        a, b = self.offsets[t], self.offsets[t + 1]
        return self.feature[a:b], self.threshold[a:b], self.left[a:b], self.right[a:b]

    def leaves(self, t: int, x: npt.ArrayLike) -> np.ndarray:
        """The leaf of every row of x in tree t: x[f] <= threshold on float32, from the root."""
        f, thr, left, right = self.tree(t)
        x = np.asarray(x, np.float32)
        node = np.zeros(len(x), np.int64)
        rows = np.arange(len(x))
        while True:
            act = left[node] >= 0
            if not act.any():
                return node
            r, nd = rows[act], node[act]
            node[act] = np.where(x[r, f[nd]] <= thr[nd], left[nd], right[nd])

    def weights(self, x: np.ndarray) -> np.ndarray:
        """(queries, training) per tree the in-bag share of each training instance in the query's leaf, averaged over the trees
        (summed tree by tree in order)."""
        T = len(self.offsets) - 1
        W = np.zeros((len(x), self.train_leaves.shape[1]))
        for t in range(T):
            M = (self.leaves(t, x)[:, None] == self.train_leaves[t][None, :]) * self.counts[t][None, :].astype(float)
            W += M / M.sum(1, keepdims=True)
        return W / T


class NearestNeighbours(Weighting):
    """1 / k on the k nearest training instances (squared Euclidean distance; ties to the earlier training instance)."""

    def __init__(self, root: Path = paths.PERFORMANCE_MODELS) -> None:
        z = np.load(root / "knn.npz")
        self.train_features, self.k = z["train_features"], int(z["k"])

    def weights(self, x: np.ndarray) -> np.ndarray:
        z = self.train_features
        d2 = (x ** 2).sum(1)[:, None] + (z ** 2).sum(1)[None, :] - 2 * x @ z.T
        w = np.zeros((len(x), len(z)))
        np.put_along_axis(w, np.argsort(d2, axis=1, kind="stable")[:, :self.k], 1.0 / self.k, axis=1)
        return w


class TrainingMean(Weighting):
    """Uniform weights over the training instances. `predict(TrainingMean(...))` is not the run's training mean under
    water-filling or the local search (docs/DEPARTURES.md G4): that is `performance.training_mean.training_mean`."""

    def __init__(self, n: int) -> None:
        self.n = n

    def weights(self, x: np.ndarray) -> np.ndarray:
        return np.full((len(x), self.n), 1.0 / self.n)


def top_k(W: np.ndarray, k: int) -> np.ndarray:
    """Each row's k largest weights (numpy's default argsort on -W, as the run), renormalised."""
    keep = np.argsort(-W, axis=1)[:, :k]
    out = np.zeros_like(W)
    np.put_along_axis(out, keep, np.take_along_axis(W, keep, 1), 1)
    return out / out.sum(1, keepdims=True)
