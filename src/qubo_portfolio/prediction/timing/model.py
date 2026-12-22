"""One configuration's call-time model: per target t in {F, s}, log t-hat = base + correction, t-hat in ms (paper, Sec. 4.1).
    base        frozen (`bases/`): SA's layout model, the others a + b n + c nnz | a + b n + c n^2
    correction  a LightGBM booster (Huber loss, 300 trees) on size terms and the instance's features (`design`)
"""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import lightgbm
import numpy as np
import numpy.typing as npt
import pandas as pd

from .bases import Base

RUNS = 1024              # runs per call
TARGETS = ("F", "s")


class CallTimeModel(Protocol):
    """Point estimates of a call's time per instance: the call time is affine in N, T(N) = F-hat + N s-hat."""

    def predict(self, sizes: pd.DataFrame, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]: ...   # (F-hat, s-hat) in ms


@dataclass(frozen=True, eq=False)
class Target:
    """One target's model: the frozen base and the LightGBM correction with its feature columns, in the booster's order."""
    base: Base
    booster: lightgbm.Booster
    columns: tuple[str, ...]

    def predict(self, target: str, rows: pd.DataFrame, features: pd.DataFrame) -> np.ndarray:
        """t-hat in ms for every row: exp(base + correction)."""
        X = design(rows, features, self.columns, log_runs=target == "F")
        return np.exp(self.base.log_ms(target, rows) + np.asarray(self.booster.predict(X)))


def design(rows: pd.DataFrame, features: pd.DataFrame, columns: Sequence[str], log_runs: bool) -> np.ndarray:
    """The booster's inputs, float64 in its column order: the size terms of `rows` (log n, log nnz, log(n^2 ln n), density, full,
    and log runs for F), then the instance's `features` by name (a missing value counts as 0)."""
    n, nnz = rows["n"].to_numpy(float), rows["nnz"].to_numpy(float)
    size = {"log_n": np.log(n), "log_nnz": np.log(nnz), "log_n2lnn": np.log(n ** 2 * np.log(n)),
            "density_eng": rows["density"].to_numpy(float), "full": (rows["layout"] == "full").to_numpy(float)}
    if log_runs:
        size["log_runs"] = np.log(rows["num_samples"].to_numpy(float))
    out = np.empty((len(rows), len(columns)), np.float64)
    for i, c in enumerate(columns):
        if c in size:
            out[:, i] = size[c]
        elif c in features:
            v = features[c].to_numpy(float)
            out[:, i] = np.where(np.isnan(v), 0.0, v)
        else:
            raise KeyError(f"no input column {c!r}")
    return out


@dataclass(frozen=True, eq=False)
class TimingModel(CallTimeModel):
    """The timing model of one configuration: its two targets. Its margins are stored beside it (margins.py, store.py)."""
    configuration: str
    algorithm: str
    device: str
    F: Target
    s: Target

    def rows(self, n: npt.ArrayLike, m: npt.ArrayLike) -> pd.DataFrame:
        """The size inputs of the model from n and m (stored off-diagonal entries nnz = 2m): nnz, density 2m / (n (n - 1)), the
        storage layout by the base's rule, and the runs per call."""
        n, m = np.asarray(n, np.int64), np.asarray(m, np.int64)
        density = 2 * m / (n * (n - 1))
        return pd.DataFrame({"n": n, "m": m, "nnz": 2 * m, "density": density, "num_samples": RUNS,
                             "layout": self.s.base.layout(n, m, density)})

    def predict(self, sizes: pd.DataFrame, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """(F-hat, s-hat) in ms: `sizes` n and m per instance, `features` the instance features, row by row."""
        rows = self.rows(sizes["n"].to_numpy(), sizes["m"].to_numpy())
        return self.F.predict("F", rows, features), self.s.predict("s", rows, features)


def predict(models: Mapping[str, CallTimeModel], configurations: Sequence[str], sizes: pd.DataFrame,
            features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(F-hat, s-hat), each (instances, configurations): every configuration's model on the instances. `sizes`: DataFrame (n, m)
    per instance; `features`: DataFrame of the instance features (same rows, any extra columns). Rows are predicted together, in
    the given order (the run predicted a split's instances in one call)."""
    F_hat, s_hat = np.zeros((len(sizes), len(configurations))), np.zeros((len(sizes), len(configurations)))
    feats = features.reset_index(drop=True)
    for c, conf in enumerate(configurations):
        F_hat[:, c], s_hat[:, c] = models[conf].predict(sizes, feats)
    return F_hat, s_hat
