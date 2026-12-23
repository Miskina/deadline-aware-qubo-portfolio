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

    @classmethod
    def fit(cls, features: pd.DataFrame) -> "Standardiser":
        """The mean and standard deviation (ddof 1) of every column that varies; a constant column is dropped."""
        sd = features.std()
        kept = features[list(sd.index[sd > 0])]
        return cls(tuple(kept.columns), kept.mean().to_numpy(), kept.std().to_numpy())

    def __call__(self, features: pd.DataFrame) -> np.ndarray:
        """(rows, columns) z-scores of a DataFrame of features."""
        return ((features[list(self.columns)].to_numpy(float) - self.mean) / self.std)


class Weighting(Protocol):
    def weights(self, x: np.ndarray) -> np.ndarray: ...   # (queries, training), rows summing to 1, for standardised features x


class Forest(Weighting):
    """Leaf co-membership of an extra-trees forest stored as arrays: per tree the training instances' leaves and in-bag counts."""

    def __init__(self, feature: np.ndarray, threshold: np.ndarray, left: np.ndarray, right: np.ndarray, offsets: np.ndarray,
                 train_leaves: np.ndarray, counts: np.ndarray) -> None:
        self.feature, self.threshold = feature.astype(np.int64), threshold
        self.left, self.right, self.offsets = left.astype(np.int64), right.astype(np.int64), offsets
        self.train_leaves, self.counts = train_leaves, counts

    @classmethod
    def load(cls, root: Path = paths.PERFORMANCE_MODELS) -> "Forest":
        return cls(**np.load(root / "forest.npz"))

    def save(self, root: Path) -> None:
        np.savez(root / "forest.npz", feature=self.feature.astype(np.int32), threshold=self.threshold, left=self.left.astype(np.int32),
                            right=self.right.astype(np.int32), offsets=self.offsets, train_leaves=self.train_leaves, counts=self.counts)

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

    def __init__(self, train_features: np.ndarray, k: int) -> None:
        self.train_features, self.k = train_features, int(k)

    @classmethod
    def load(cls, root: Path = paths.PERFORMANCE_MODELS) -> "NearestNeighbours":
        return cls(**np.load(root / "knn.npz"))

    def save(self, root: Path) -> None:
        np.savez(root / "knn.npz", train_features=self.train_features, k=np.int64(self.k))

    def weights(self, x: np.ndarray) -> np.ndarray:
        z = self.train_features
        d2 = (x ** 2).sum(1)[:, None] + (z ** 2).sum(1)[None, :] - 2 * x @ z.T
        w = np.zeros((len(x), len(z)))
        np.put_along_axis(w, np.argsort(d2, axis=1, kind="stable")[:, :self.k], 1.0 / self.k, axis=1)
        return w


class TrainingMean(Weighting):
    """Uniform weights over the training instances. `predict(TrainingMean(...))` is not the run's training mean under
    water-filling or the local search: that is `performance.training_mean.training_mean`."""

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
