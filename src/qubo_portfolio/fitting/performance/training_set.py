"""The training instances and what the predictors read of them."""
from dataclasses import dataclass

import pandas as pd

from ... import paths
from ...data import datasets, features
from ...prediction.performance import quality_features

UNIVERSE = paths.PROCESSED / "splits/instances_n50_1000.txt"   # 50 <= n <= 1,000


@dataclass(frozen=True, eq=False)
class TrainingSet:
    names: list[str]
    pools: list[str]
    features: pd.DataFrame     # one row per instance, columns features.PERFORMANCE


def load() -> TrainingSet:
    """The training instances of both pools within the size limits, in sorted order: the order of the weights' columns."""
    allowed = set(UNIVERSE.read_text().split())
    names = sorted(x for split in (paths.SPLITS_MAXCUT, paths.SPLITS_GENERATED) for x in (split / "train.txt").read_text().split() if x in allowed)
    master = datasets.instances()
    pools = [master[x]["pool"] for x in names]
    return TrainingSet(names, pools, quality_features(names, pools)[list(features.PERFORMANCE)])
