"""The stored performance models and their inputs: processed/models/performance/ (paths.PERFORMANCE_MODELS; standardiser.json,
train.txt, forest.npz, knn.npz, converted once from the paper's fitted models) and the QUBO feature tables
processed/features/qubo/{mqlib,generated}.csv, or those of another features folder."""
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ... import paths
from ...data.tables import read_exact, require_unique
from .weights import Standardiser


def load_standardiser(root: Path = paths.PERFORMANCE_MODELS) -> Standardiser:
    p = json.loads((root / "standardiser.json").read_text())
    return Standardiser(tuple(p["columns"]), np.asarray(p["mean"], float), np.asarray(p["std"], float))


def save_standardiser(standardiser: Standardiser, root: Path) -> None:
    p = dict(columns=list(standardiser.columns), mean=standardiser.mean.tolist(), std=standardiser.std.tolist())
    (root / "standardiser.json").write_text(json.dumps(p, indent=1) + "\n")


def load_train(root: Path = paths.PERFORMANCE_MODELS) -> list[str]:
    """The training instances, in the order of the weights' columns."""
    return (root / "train.txt").read_text().split()


def quality_features(names: Sequence[str], pools: Sequence[str], data: Path = paths.DATA, features: Path | None = None) -> pd.DataFrame:
    """The QUBO features of the instances (read exactly) from qubo/{mqlib,generated}.csv of the folder `features`, by default the stored one."""
    parts = []
    for pool in sorted(set(pools)):
        table = paths.feature_table(paths.qubo_features(pool), features, data)
        f = read_exact(table)
        f["graphname"] = f.graphname.astype(str).str.replace(".zip", "", regex=False)
        parts.append(f.set_index("graphname"))
        require_unique(parts[-1].index, table)
    f = pd.concat(parts)
    if missing := [n for n in names if n not in f.index]:
        raise ValueError(f"{len(missing)} of {len(names)} instances have no features, e.g. {missing[0]}")
    return f.loc[list(names)]
