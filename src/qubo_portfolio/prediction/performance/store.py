"""The stored performance models and their inputs: processed/models/performance/ (paths.PERFORMANCE_MODELS; standardiser.json,
train.txt, forest.npz, knn.npz, converted once from the paper's fitted models) and the QUBO feature tables
processed/features/qubo/{mqlib,generated}.csv."""
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ... import paths
from ...data import layout
from ...data.tables import read_exact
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


def quality_features(names: Sequence[str], pools: Sequence[str], data: Path = paths.DATA) -> pd.DataFrame:
    """The QUBO features of the instances from the stored tables processed/features/qubo/{mqlib,generated}.csv (read exactly)."""
    parts = []
    for pool in sorted(set(pools)):
        f = read_exact(data / layout.path("qubo_features", pool))
        f["graphname"] = f.graphname.astype(str).str.replace(".zip", "", regex=False)
        parts.append(f.set_index("graphname"))
    f = pd.concat(parts)
    return f.loc[list(names)]
