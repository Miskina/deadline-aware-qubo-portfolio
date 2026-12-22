"""Batches: the jobs that arrive together, as the run drew them, and as the data set descriptions store them
(datasets/batches.json the evaluation, training_batches.json the training instances, double_batches.json twice as many jobs as
devices)."""
from collections.abc import Sequence

import numpy as np

from . import datasets

SEED = 0


def draw(names: Sequence[str], size: int, seed: int = SEED) -> list[tuple[str, ...]]:
    """A seeded permutation of the names cut into groups of `size`; the incomplete last group is dropped."""
    order = np.random.default_rng(seed).permutation(len(names))
    return [tuple(names[int(i)] for i in order[a:a + size]) for a in range(0, len(names) - size + 1, size)]


def stored(description: str, split: str, size: int) -> list[tuple[str, ...]]:
    """The batches of one split and size of a data set description, in the order of their numbers."""
    mine = [b for b in datasets.batches(description) if b["split"] == split and b["size"] == size]
    return [tuple(b["instances"]) for b in sorted(mine, key=lambda b: b["batch"])]
