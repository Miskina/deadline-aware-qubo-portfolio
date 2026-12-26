"""Training set. Fitting one configuration's timing model: per target t in {F, s}, a base and a LightGBM correction fitted on
log(t measured) - base with the run's fixed settings (paper, Sec. 4.1).

Bases: `given` (SA's layout model, frozen: its parameters are read from a base.json), `linear_runs` (a + b n + c nnz | a + b n +
c n^2 by NNLS on relative error, on the synthetic base runs of the description), `linear_own` (the same, on the model's own
training rows; refitted per out-of-fold fold).

    python -m qubo_portfolio.fitting.timing.fit --out data/results/refit/timing_<date> [--threads 4] [--only CONF ...] [--features FOLDER]
refits RUN_FITS into a new folder (models, manifests, out-of-fold predictions); never overwrites.
"""
import hashlib
import json
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm
import numpy as np
import pandas as pd
from scipy.optimize import nnls

from ... import paths
from ...data.tables import require_finite
from ...prediction.timing.bases import Base
from ...prediction.timing.bases.linear import LinearBase
from ...prediction.timing.bases.sa_layout import LayoutBase
from ...prediction.timing.model import TARGETS, design
from . import training_data as td

LGBM: dict[str, Any] = dict(objective="huber", alpha=0.1, n_estimators=300, learning_rate=0.05, min_child_samples=5,
                            random_state=0, verbose=-1)
THREADS = 4
LINEAR_TERMS = ["sparse 1", "sparse n", "sparse nnz", "dense 1", "dense n", "dense n^2"]


@dataclass(frozen=True)
class TargetSpec:
    base: str                                     # "given", "linear_runs" or "linear_own"
    extras: tuple[str, ...] = ()                  # td.EXTRAS the model reads (deg_cv, hot_share, the FPGA's streamed work)


@dataclass(frozen=True)
class FitSpec:
    configuration: str                            # the run's name, e.g. "bSB/GPU@strix"
    algorithm: str
    device: str
    description: str                              # datasets/<name>.json
    measured_as: str                              # the configuration's name in the description and the measured files
    steps: int | None                             # step filter of the training runs (None: every count)
    F: TargetSpec
    s: TargetSpec
    base_order: tuple[tuple[str, int | None], ...] = ()   # linear_runs: training_data.base_rows groups
    given_base: str = ""                          # given: base.json under data/ whose targets' "base" are taken
    feature_set: str = "run_graph_metrics"
    production_only: bool = False                 # the run kept both encodings where both were measured

    def target(self, t: str) -> TargetSpec:
        return self.F if t == "F" else self.s


_S11 = (("_small_", 100), ("_dense100_", 100), ("_large_", 20))
_S3 = (("sb_", 100),)
_SB = TargetSpec("linear_runs", ("deg_cv",))
_OWN = TargetSpec("linear_own", ("deg_cv",))
_FPGA = TargetSpec("linear_own", ("deg_cv", "fpga_vectors", "fpga_n_pad"))
_SA_F, _SA_s = TargetSpec("given"), TargetSpec("given", ("hot_share",))
_SA_BASE = "processed/models/timing/sa/{}/base.json"

RUN_FITS: tuple[FitSpec, ...] = (   # the paper's run: 11 configurations, the run's order
    FitSpec("SA/CPU", "sa", "m1_cpu", "timing_m1", "SA/CPU", 100, _SA_F, _SA_s, given_base=_SA_BASE.format("m1_cpu")),
    FitSpec("bSB/CPU", "bsb", "m1_cpu", "timing_m1", "bSB/CPU", 100, _SB, _SB, base_order=_S11),
    FitSpec("bSB/CUDA", "bsb", "m1_cuda", "timing_m1", "bSB/CUDA", 100, _SB, _SB, base_order=_S3),
    FitSpec("dSB/CPU", "dsb", "m1_cpu", "timing_m1", "dSB/CPU", 100, _SB, _SB, base_order=_S11),
    FitSpec("dSB/CUDA", "dsb", "m1_cuda", "timing_m1", "dSB/CUDA", 100, _SB, _SB, base_order=_S3),
    FitSpec("tabu/CPU", "tabu", "m1_cpu", "timing_m1", "tabu/CPU", None, _OWN, _OWN),
    FitSpec("SA/CPU@strix", "sa", "m2_cpu", "timing_m2", "SA/CPU", None, _SA_F, _SA_s, given_base=_SA_BASE.format("m2_cpu")),
    FitSpec("bSB/GPU@strix", "bsb", "m2_gpu", "timing_m2", "bSB/CUDA", None, _SB, _SB, base_order=_S3),
    FitSpec("dSB/GPU@strix", "dsb", "m2_gpu", "timing_m2", "dSB/CUDA", None, _SB, _SB, base_order=_S3),
    FitSpec("tabu/CPU@strix", "tabu", "m2_cpu", "timing_m2", "tabu/CPU", None, _OWN, _OWN),
    FitSpec("dSB/FPGA", "dsb", "fpga", "timing_fpga", "dSB/FPGA", 510, _FPGA, _FPGA),
)


def linear_fit(rows: pd.DataFrame, target: str) -> np.ndarray:
    """The six coefficients of a + b n + c nnz (sparse) | a + b n + c n^2 (dense): NNLS on the relative error, unit weights."""
    n, nnz = rows["n"].to_numpy(float), rows["nnz"].to_numpy(float)
    dense = (rows["encoding"] == "dense").to_numpy()
    A = np.column_stack([np.where(dense, 0, 1), np.where(dense, 0, n), np.where(dense, 0, nnz),
                         np.where(dense, 1, 0), np.where(dense, n, 0), np.where(dense, n ** 2, 0)]).astype(float)
    y = rows[f"{target}_ms"].to_numpy(float)
    sw = np.sqrt(np.ones(len(y)))
    return nnls(A / y[:, None] * sw[:, None], sw, maxiter=50 * A.shape[1])[0]


def linear_params(coef: np.ndarray) -> dict[str, Any]:
    return dict(kind="linear", terms=LINEAR_TERMS, coefficients=[float(v) for v in coef])


def make_base(params: Mapping[str, Any]) -> Base:
    return LinearBase(params) if params["kind"] == "linear" else LayoutBase(params)


def base_view(rows: pd.DataFrame, params: Mapping[str, Any]) -> pd.DataFrame:
    """The rows as a linear base reads them: its storage from the measured encoding (the m2 server names a row's layout by its
    encoding, which the correction's `full` term reads as is)."""
    if params["kind"] != "linear":
        return rows
    return rows.assign(layout=np.where(rows["encoding"] == "dense", "full", "csr"))


def base_log(params: Mapping[str, Any], target: str, rows: pd.DataFrame) -> np.ndarray:
    return make_base(params).log_ms(target, base_view(rows, params))


def correction(rows: pd.DataFrame, features: pd.DataFrame, columns: tuple[str, ...], params: Mapping[str, Any], target: str,
               threads: int) -> lightgbm.Booster:
    """The LightGBM correction on log(measured) - base, unit sample weights, the run's settings, `threads` threads."""
    y = np.log(rows[f"{target}_ms"].to_numpy(float))
    X = pd.DataFrame(design(rows, features, columns, log_runs=target == "F"), columns=pd.Index(list(columns)))
    est = lightgbm.LGBMRegressor(**LGBM, n_jobs=threads)
    est.fit(X, y - base_log(params, target, rows), sample_weight=np.ones(len(rows)))
    return est.booster_


def predict(booster: lightgbm.Booster, params: Mapping[str, Any], columns: tuple[str, ...], target: str, rows: pd.DataFrame,
            features: pd.DataFrame) -> np.ndarray:
    """t-hat in ms: exp(base + correction)."""
    X = design(rows, features, columns, log_runs=target == "F")
    return np.exp(base_log(params, target, rows) + np.asarray(booster.predict(X)))


@dataclass
class Prepared:
    """One target's inputs: its training rows, their features, the booster's columns, the base and the rows it was fitted on."""
    rows: pd.DataFrame
    features: pd.DataFrame
    columns: tuple[str, ...]
    base: dict[str, Any]
    base_rows: pd.DataFrame | None


@dataclass
class Fitted:
    data: Prepared
    booster: lightgbm.Booster


def features_of(spec: FitSpec, rows: pd.DataFrame, data: Path = paths.DATA, features: Path | None = None) -> pd.DataFrame:
    return td.FEATURE_SETS[spec.feature_set].table(rows, data, features)


def given_base(spec: FitSpec, target: str, data: Path = paths.DATA) -> dict[str, Any]:
    return dict(json.loads((Path(data) / spec.given_base).read_text())["targets"][target]["base"])


def base_params(spec: FitSpec, target: str, rows: pd.DataFrame, data: Path = paths.DATA) -> tuple[dict[str, Any], pd.DataFrame | None]:
    """The base of a target, and the rows it was fitted on (None for a given base)."""
    kind = spec.target(target).base
    if kind == "given":
        return given_base(spec, target, data), None
    if kind == "linear_own":
        return linear_params(linear_fit(rows, target)), rows
    b = td.finite(td.base_rows(spec.description, spec.measured_as, spec.base_order, data), target)
    return linear_params(linear_fit(b, target)), b


def require_inputs(spec: FitSpec, target: str, rows: pd.DataFrame, features: pd.DataFrame, columns: Sequence[str]) -> None:
    """Stops unless every row is there once and has everything this target's model reads. What it does not read may be missing: only SA's
    s reads hot_share, only the FPGA its counts, and the other solvers were also measured on instances without them."""
    reader, names = f"{spec.configuration} {target}", list(rows.instance)
    if rows.empty or rows.duplicated(["key", "encoding"]).any():
        raise ValueError(f"{reader}: no training rows, or an instance and encoding twice")
    require_finite(rows, ["n", "m", "nnz", "density", "num_samples"], names, reader)
    require_finite(features, [c for c in columns if c in features], names, reader)


def prepare(spec: FitSpec, target: str, rows: pd.DataFrame, data: Path = paths.DATA, features: Path | None = None) -> Prepared:
    """One target's inputs from the configuration's training rows (those with the target measured) and its base; stops if one is missing."""
    rows = td.finite(rows, target)
    feats = features_of(spec, rows, data, features)
    columns = td.model_columns(list(feats.columns), spec.target(target).extras, target)
    require_inputs(spec, target, rows, feats, columns)
    return Prepared(rows, feats, columns, *base_params(spec, target, rows, data))


def prepare_configuration(spec: FitSpec, data: Path = paths.DATA, features: Path | None = None) -> dict[str, Prepared]:
    rows = td.training_rows(spec.description, spec.measured_as, "train", spec.steps, spec.production_only, data)
    return {t: prepare(spec, t, rows, data, features) for t in TARGETS}


def fit_configuration(spec: FitSpec, threads: int = THREADS, data: Path = paths.DATA, features: Path | None = None) -> dict[str, Fitted]:
    out = {}
    for t, p in prepare_configuration(spec, data, features).items():
        out[t] = Fitted(p, correction(p.rows, p.features, p.columns, p.base, t, threads))
    return out


# ------------------------------------------------------------------ the manifest's inputs and settings

def matrix_sha256(X: np.ndarray, columns: Sequence[str]) -> str:
    """sha256 of a matrix in canonical form: the column names tab-separated, then each row's values as float.hex."""
    h = hashlib.sha256(("\t".join(columns) + "\n").encode())
    for row in np.asarray(X, np.float64):
        h.update((" ".join(float.hex(float(v)) for v in row) + "\n").encode())
    return h.hexdigest()


def keys_sha256(rows: pd.DataFrame) -> str:
    """sha256 of the rows' `key|encoding`, one per line, in row order."""
    return hashlib.sha256("".join(f"{k}|{e}\n" for k, e in zip(rows.key, rows.encoding)).encode()).hexdigest()


def _git() -> dict[str, Any]:
    run = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=paths.REPO).stdout.strip()
    return dict(commit=run("rev-parse", "HEAD"), dirty=bool(run("status", "--porcelain", "--untracked-files=no")))


def record(spec: FitSpec, prepared: Mapping[str, Prepared], threads: int, features: Path | None = None) -> dict[str, Any]:
    """The manifest of a fit without its outputs: inputs (description, units, the features folder if not the stored one, feature set, per target the columns and
    fingerprints of the design matrix, rows and base rows) and settings."""
    import platform

    import scipy
    from ...data.index import sha256
    from ...evaluation.experiment.provenance import shown
    from ...prediction.timing.store import units
    d = td.description(spec.description)
    used = list(d["sources"][spec.measured_as])
    if any(spec.target(t).base == "linear_runs" for t in TARGETS):
        used += d["base_sources"][spec.measured_as]
    fs = td.FEATURE_SETS[spec.feature_set]
    files = [str(p.relative_to(paths.DATA)) for p in (*fs.files, *(fs.computed if features is None else ()), td.SPLITS_MAXCUT, td.SPLITS_GENERATED)]
    files += [spec.given_base] if spec.given_base else []
    targets = {}
    for t, p in prepared.items():
        X = design(p.rows, p.features, p.columns, log_runs=t == "F")
        targets[t] = dict(columns=list(p.columns), matrix_sha256=matrix_sha256(X, p.columns), rows=len(p.rows),
                          keys_sha256=keys_sha256(p.rows), base_rows=None if p.base_rows is None else len(p.base_rows),
                          base_keys_sha256=None if p.base_rows is None else keys_sha256(p.base_rows))
    inputs: dict[str, Any] = dict(description=dict(name=spec.description, sha256=sha256(paths.DATASETS / f"{spec.description}.json")),
                                  units=units(used + files),
                                  feature_set=dict(name=fs.name, columns=list(prepared["F"].features.columns), reproduction_only=fs.reproduction_only),
                                  targets=targets)
    if features is not None:
        tables = [p.relative_to(paths.FEATURES) for p in fs.computed]
        inputs["features"] = dict(folder=shown(features.absolute()), files={str(p): sha256(features / p) for p in tables})
    base = {t: dict(kind=spec.target(t).base, params=p.base) for t, p in prepared.items()}
    settings = dict(measured_as=spec.measured_as, steps=spec.steps, production_only=spec.production_only,
                    base_order=[list(x) for x in spec.base_order], base=base, extras={t: list(spec.target(t).extras) for t in TARGETS},
                    lightgbm=dict(LGBM, n_jobs=threads), threads=threads, sample_weight=1.0, folds="sha256(key) mod 5",
                    quantile=0.9, rounding="%.6g",
                    versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                                  scipy=scipy.__version__, lightgbm=lightgbm.__version__),
                    commit=_git())
    return dict(kind="fit", configuration=spec.configuration, algorithm=spec.algorithm, device=spec.device, inputs=inputs,
                settings=settings)


def main() -> None:
    import argparse
    import time

    from ...prediction.timing import store
    from . import calibrate
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--threads", type=int, default=THREADS)
    a.add_argument("--only", nargs="*", default=[], metavar="CONFIGURATION")
    a.add_argument("--features", type=Path, default=paths.FEATURES, help="a folder of qubo_portfolio.features.tables; default: the stored one")
    args = a.parse_args()
    features = None if args.features.resolve() == paths.FEATURES.resolve() else args.features
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; a refit never overwrites")
    specs = [s for s in RUN_FITS if not args.only or s.configuration in args.only]
    if set(args.only) - {s.configuration for s in specs}:
        raise SystemExit(f"--only: unknown {sorted(set(args.only) - {s.configuration for s in specs})}")
    args.out.mkdir(parents=True)
    oof = []
    for spec in specs:
        t0 = time.perf_counter()
        fitted = fit_configuration(spec, args.threads, features=features)
        folds = {t: calibrate.out_of_fold(spec, t, fitted[t], args.threads) for t in TARGETS}
        q90 = calibrate.q90(calibrate.log_errors(folds["F"], folds["s"]))
        targets = {t: (f.booster, f.data.base, f.data.columns) for t, f in fitted.items()}
        rec = record(spec, {t: f.data for t, f in fitted.items()}, args.threads, features)
        store.save(args.out / spec.algorithm / spec.device, spec.configuration, targets, q90, rec)
        oof += [f.assign(configuration=spec.configuration, target=t) for t, f in folds.items()]
        print(f"{spec.configuration}: {time.perf_counter() - t0:.0f} s", flush=True)
    pd.concat(oof, ignore_index=True).to_csv(args.out / "oof.csv.gz", index=False, float_format="%.17g")


if __name__ == "__main__":
    main()
