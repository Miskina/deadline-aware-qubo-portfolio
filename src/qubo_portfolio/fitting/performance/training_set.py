"""The training instances and what the predictors read of them."""
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ... import paths
from ...data import datasets
from ...data.tables import require_finite
from ...features import columns
from ...prediction.performance import quality_features

UNIVERSE = paths.PROCESSED / "splits/instances_n50_1000.txt"   # 50 <= n <= 1,000


@dataclass(frozen=True, eq=False)
class TrainingSet:
    names: list[str]
    pools: list[str]
    features: pd.DataFrame     # one row per instance, columns.PERFORMANCE


def load(features: Path | None = None) -> TrainingSet:
    """The training instances of both pools within the size limits, in sorted order: the order of the weights' columns. `features`: the
    features folder, by default the stored one. Stops if an instance is there twice or lacks a feature."""
    allowed = set(UNIVERSE.read_text().split())
    names = sorted(x for split in (paths.SPLITS_MAXCUT, paths.SPLITS_GENERATED) for x in (split / "train.txt").read_text().split() if x in allowed)
    master = datasets.instances()
    pools = [master[x]["pool"] for x in names]
    if len(set(names)) != len(names):
        raise ValueError("a training instance is in the splits twice")
    table = quality_features(names, pools, features=features)
    require_finite(table, columns.PERFORMANCE, names, "the forest and the kNN")
    return TrainingSet(names, pools, table.loc[:, list(columns.PERFORMANCE)])
