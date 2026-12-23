"""Growing the forest: scikit-learn's extremely randomised trees, every column considered at each split, no bootstrap."""
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from ...prediction.performance import Forest

TOGETHER = 10     # trees grown at a time: scikit-learn keeps the targets' mean in every node, about 170 MB a tree


@dataclass(frozen=True)
class Tree:
    feature: np.ndarray
    threshold: np.ndarray
    left: np.ndarray
    right: np.ndarray
    train_leaves: np.ndarray


class Grower:
    """A forest that can be asked for more trees: the first ones do not depend on how many follow, nor on the number of threads."""

    def __init__(self, x: np.ndarray, targets: np.ndarray, leaf_size: int, seed: int = 0, threads: int = 4) -> None:
        self.x, self.targets = x, targets
        self.model = ExtraTreesRegressor(n_estimators=0, min_samples_leaf=leaf_size, max_features=1., bootstrap=False, warm_start=True,
                                         n_jobs=threads, random_state=seed)
        self.trees: list[Tree] = []

    def forest(self, trees: int) -> Forest:
        """The first `trees` trees."""
        while len(self.trees) < trees:
            self._grow(min(TOGETHER, trees - len(self.trees)))
        chosen = self.trees[:trees]
        leaves = np.stack([t.train_leaves for t in chosen])
        joined = {k: np.concatenate([getattr(t, k) for t in chosen]) for k in ("feature", "threshold", "left", "right")}
        return Forest(**joined, offsets=np.r_[0, np.cumsum([len(t.feature) for t in chosen])].astype(np.int64), train_leaves=leaves,
                      counts=np.ones(leaves.shape, np.uint16))

    def _grow(self, more: int) -> None:
        done = len(self.trees)
        self.model.set_params(n_estimators=done + more).fit(self.x, self.targets)
        for i in range(done, done + more):
            grown = self.model.estimators_[i]
            t = grown.tree_
            self.trees.append(Tree(t.feature.astype(np.int32), t.threshold.copy(), t.children_left.astype(np.int32),
                                   t.children_right.astype(np.int32), grown.apply(self.x).astype(np.int32)))
            self.model.estimators_[i] = None   # frees the node means; scikit-learn needs only the list's length to go on
