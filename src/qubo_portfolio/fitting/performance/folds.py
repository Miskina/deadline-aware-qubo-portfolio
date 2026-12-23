"""Folds of the training instances for the tuning."""
from collections.abc import Sequence

import numpy as np
import pandas as pd

from ... import paths

POOLS = ("mqlib", "generated")     # the order in which the paper's run drew the pools from one random generator


def graph_groups(names: Sequence[str]) -> list[str]:
    """The group of every instance: copies of one graph share theirs, any other instance is its own."""
    group = pd.read_csv(paths.SPLITS_MAXCUT / "duplicate_graphs.csv").set_index("instance").group
    return [f"dup{group[n]}" if n in group.index else n for n in names]


def folds(pools: Sequence[str], groups: Sequence[str], k: int = 3, seed: int = 0) -> np.ndarray:
    """The fold (0 .. k - 1) of every instance: per pool the groups are shuffled and dealt out in turn, so no group is split."""
    if unknown := set(pools) - set(POOLS):
        raise ValueError(f"unknown pools {sorted(unknown)}")
    rng, fold = np.random.default_rng(seed), {}
    for pool in POOLS:
        own = sorted({g for g, p in zip(groups, pools) if p == pool})
        fold.update({own[g]: i % k for i, g in enumerate(rng.permutation(len(own)))})
    return np.array([fold[g] for g in groups])
