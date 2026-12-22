"""Training set. The margins of a configuration's call-time model (design note 17; paper, Sec. 4.1): out-of-fold predictions on its training
rows (5 folds by sha256(key) mod 5; a base fitted on the model's own rows is refitted per fold), the errors
e = log(measured / predicted) of F and s paired per (instance, encoding), and their q90 per target. `margins.Margins.of` turns
them into 1 + max(0, expm1(q90)). The run stored the q90 rounded to 6 significant digits (store.ROUNDING)."""
import hashlib
from collections.abc import Sequence

import numpy as np
import pandas as pd

from .fit import THREADS, FitSpec, Fitted, correction, linear_fit, linear_params, predict
from .training_data import frame

FOLDS = 5
QUANTILE = 0.9
PAIR = ["key", "encoding", "n", "density"]


def fold_of(keys: Sequence[str]) -> np.ndarray:
    """The fold of each row: sha256 of its measured key, mod 5."""
    return np.array([int(hashlib.sha256(k.encode()).hexdigest(), 16) % FOLDS for k in keys], dtype=np.int64)


def out_of_fold(spec: FitSpec, target: str, fitted: Fitted, threads: int = THREADS) -> pd.DataFrame:
    """Every training row predicted by the model fitted on the other four folds: key, encoding, n, density, fold, measured,
    predicted (ms)."""
    p = fitted.data
    rows, feats = p.rows, p.features.reset_index(drop=True)
    fold = fold_of(list(rows.key))
    pred = np.full(len(rows), np.nan)
    for f in range(FOLDS):
        te = fold == f
        tr_rows, tr_feats = frame(rows[~te]).reset_index(drop=True), frame(feats[~te]).reset_index(drop=True)
        params = linear_params(linear_fit(tr_rows, target)) if spec.target(target).base == "linear_own" else p.base
        booster = correction(tr_rows, tr_feats, p.columns, params, target, threads)
        pred[te] = predict(booster, params, p.columns, target, frame(rows[te]).reset_index(drop=True),
                           frame(feats[te]).reset_index(drop=True))
    return frame(rows[PAIR]).assign(fold=fold, measured=rows[f"{target}_ms"].to_numpy(float), predicted=pred)


def log_errors(F: pd.DataFrame, s: pd.DataFrame) -> pd.DataFrame:
    """e_F, e_s = log(measured / predicted) of the rows with both targets, paired on (key, encoding, n, density)."""
    W = pd.concat([F.assign(target="F"), s.assign(target="s")]).pivot_table(
        index=PAIR, columns="target", values=["measured", "predicted"]).dropna()
    W.columns = [f"{x}_{y}" for x, y in W.columns]
    return pd.DataFrame({"e_F": np.log(W.measured_F / W.predicted_F), "e_s": np.log(W.measured_s / W.predicted_s)}).reset_index()


def q90(errors: pd.DataFrame) -> dict[str, float]:
    """The q90 of e_F and e_s (pandas' linear interpolation, as the run)."""
    return {t: float(errors[f"e_{t}"].quantile(QUANTILE)) for t in ("F", "s")}
