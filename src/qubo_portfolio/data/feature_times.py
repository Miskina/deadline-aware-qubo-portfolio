"""How long the predictors' features of an instance take to extract, as measured once per instance: the decision time D-hat of a
batch contains its slowest extraction (paper, Sec. 4.1)."""
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .. import paths
from .tables import read_exact

GROUPS = ("G0", "G2", "G3", "G4")   # the feature groups the predictors read, besides the MQLib metrics (`mqlib`) and hot_share


def feature_ms(names: Sequence[str], data: Path = paths.DATA) -> np.ndarray:
    """(instances,) the extraction time in ms: the effective form, the groups, the MQLib metrics, hot_share (added in the run's
    order: the last bit depends on it)."""
    t = read_exact(paths.within(data, paths.FEATURE_TIMES))
    t.index = t.graphname.str.replace(".zip", "", regex=False)
    if not t.index.is_unique:
        raise ValueError(f"{paths.FEATURE_TIMES.name}: an instance occurs twice")
    t = t.loc[list(names)]
    groups = sum(t[f"t_{g}_s"].to_numpy() for g in GROUPS)
    return 1e3 * (t.t_effective_s.to_numpy() + groups + t.t_mqlib_s.to_numpy() + t.t_hot_s.to_numpy())
