"""Gate of the timing fit: the 22 timing models refitted by this repository with the run's inputs equal the stored
ones, bit for bit.

    .venv/bin/python tests/gates/gate_timing_fit.py [--refit DIR] [--features FOLDER]

DIR is a folder written by `python -m qubo_portfolio.fitting.timing.fit` (rule timing_models); without it the refit runs into
a temporary folder (about a minute and a half, 4 threads). FOLDER: the features it was fitted on, if not the stored ones; every
check then reads them.
 1 rows        training, validation and test rows and the base runs' rows = the build's datasets (every measured value), and the
               boosters' input matrices = those built from the datasets' feature columns
 2 bases       the refit's base.json bases = the stored ones; linear ones = the build's bases/s0__*.json coefficients
 3 boosters    F.txt, s.txt = the stored text outside the parameter block (which records the thread count)
 4 predictions validation and test rows: = the build's predictions/<model>__<dataset>.csv; the run's planning inputs:
               run_predict with the refit models (loaded with their manifests) = estimates.csv (lgbm_huber), every instance
 5 out-of-fold folds and predictions = processed/margins/oof.csv, every training row
 6 margins     q90 = the q90 of the stored oof.csv (full precision); %.6g of it = margins.json and params.csv; the refit's margins
               = protocol.json's
 7 manifests   the refit's files are intact and its inputs current; its fingerprints = the converted models' manifests
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from qubo_portfolio import paths  # noqa: E402
from qubo_portfolio.data import datasets, portfolio  # noqa: E402
from qubo_portfolio.prediction import timing  # noqa: E402
from qubo_portfolio.fitting.timing import calibrate, fit  # noqa: E402
from qubo_portfolio.fitting.timing import training_data as td  # noqa: E402
from qubo_portfolio.prediction.timing import store  # noqa: E402
from qubo_portfolio.prediction.timing.model import design  # noqa: E402

ROW_COLUMNS = ["key", "encoding", "layout", "production", "n", "m", "nnz", "density", "num_samples", "steps", "F_ms", "s_ms"]
STORED_OOF = paths.PROCESSED / "margins/oof.csv"
PARAMS = paths.PROCESSED / "margins/params.csv"


def strip_parameters(text):
    return re.sub(r"\nparameters:\n.*?\nend of parameters\n", "\n", text, flags=re.S)


def build_of(spec):
    root = paths.PROCESSED / f"timing_models/{spec.description.removeprefix('timing_')}/build"
    cfg = json.loads((root / "config.json").read_text())
    stored = json.loads((paths.TIMING_MODELS / spec.algorithm / spec.device / "base.json").read_text())
    models = {t: next(m for m in cfg["models"] if m["id"] == stored["targets"][t]["model"]) for t in ("F", "s")}
    return root, cfg, models


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind == "f" or b.dtype.kind == "f":
        a, b = a.astype(float), b.astype(float)
        return bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))
    return bool(np.all(a == b))


def dataset(root, name):
    return common.read_csv(root / "datasets" / f"{name}.csv")


def their_features(d):
    f = d[[c for c in d.columns if c.startswith("f_")]].copy()
    f.columns = [c[2:] for c in f.columns]
    return f


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--refit", type=Path)
    a.add_argument("--features", type=Path, default=None)
    args = a.parse_args()
    computed = [] if args.features is None else ["--features", str(args.features)]
    tmp = None
    if args.refit is None:
        tmp = tempfile.TemporaryDirectory()
        args.refit = Path(tmp.name) / "refit"
        t0 = time.perf_counter()
        subprocess.run([sys.executable, "-m", "qubo_portfolio.fitting.timing.fit", "--out", str(args.refit), *computed], check=True)
        print(f"refit: {time.perf_counter() - t0:.0f} s", flush=True)
    n, bad, first = Counter(), Counter(), {}

    def check(what, ok, where, count=1):
        n[what] += count
        if not ok:
            bad[what] += count
            first.setdefault(what, where)

    stored_oof = common.read_csv(STORED_OOF)
    refit_oof = common.read_csv(args.refit / "oof.csv.gz")
    params = common.read_csv(PARAMS).set_index("configuration")
    for spec in fit.RUN_FITS:
        root, cfg, models = build_of(spec)
        folder, stored = args.refit / spec.algorithm / spec.device, paths.TIMING_MODELS / spec.algorithm / spec.device
        prepared = fit.prepare_configuration(spec, features=args.features)
        mine_base = json.loads((folder / "base.json").read_text())["targets"]
        their_base = json.loads((stored / "base.json").read_text())["targets"]
        for t in ("F", "s"):
            m, p = models[t], prepared[t]
            where = f"{spec.configuration} {t}"
            # 1 rows
            for split in ("train", "valid", "test"):
                name = m["train"] if split == "train" else next(x for x in m["evaluate"] if x.endswith("_" + split))
                ref = dataset(root, name)
                ref = ref[np.isfinite(ref[f"{t}_ms"])].reset_index(drop=True)
                rows = p.rows if split == "train" else td.finite(td.training_rows(spec.description, spec.measured_as, split, spec.steps), t)
                ok = len(rows) == len(ref) and all(same(rows[c], ref[c]) for c in ROW_COLUMNS)
                check("1 rows (configuration x target x split)", ok, f"{where} {split}")
                if split == "train" and ok:
                    X = design(rows, p.features, p.columns, log_runs=t == "F")
                    Y = design(ref, their_features(ref), p.columns, log_runs=t == "F")
                    check("1 design matrix values", np.array_equal(X, Y), where, X.size)
            if p.base_rows is not None and spec.target(t).base == "linear_runs":
                fit_on = next(b["fit_on"][spec.measured_as] for b in cfg["bases"].values() if b.get("family") == "s0"
                              and spec.measured_as in b.get("fit_on", {}))
                ref = dataset(root, fit_on)
                ref = ref[np.isfinite(ref[f"{t}_ms"])].reset_index(drop=True)
                ok = len(p.base_rows) == len(ref) and all(same(p.base_rows[c], ref[c]) for c in ROW_COLUMNS)
                check("1 base-run rows", ok, where)
            # 2 bases
            check("2 base (configuration x target)", mine_base[t]["base"] == their_base[t]["base"], where)
            if mine_base[t]["base"]["kind"] == "linear":
                s0 = [json.loads(f.read_text()) for f in sorted((root / "bases").glob(f"s0__{m['base_fit']}__*__{t}.json"))]
                s0 = next(j for j in s0 if j["configuration"] == spec.measured_as)
                check("2 linear coefficients = the build's s0 json", mine_base[t]["base"]["coefficients"] == s0["coef_list"], where)
            check("2 booster columns = stored", mine_base[t]["columns"] == their_base[t]["columns"], where)
            # 3 boosters
            text = (folder / f"{t}.txt").read_text()
            check("3 booster text outside parameters", strip_parameters(text) == strip_parameters((stored / f"{t}.txt").read_text()), where)
            # 4 predictions on the build's validation and test rows
            import lightgbm
            booster = lightgbm.Booster(model_str=text)
            for name in m["evaluate"]:
                split = name.rsplit("_", 1)[1]
                rows = td.finite(td.training_rows(spec.description, spec.measured_as, split, spec.steps), t)
                pred = fit.predict(booster, mine_base[t]["base"], tuple(mine_base[t]["columns"]), t, rows, fit.features_of(spec, rows, features=args.features))
                ref = common.read_csv(root / "predictions" / f"{m['id']}__{name}.csv").set_index("row_id").predicted
                ids = spec.measured_as + "|" + rows.key + "|" + rows.encoding
                ok = len(ref) == len(rows) and np.array_equal(pred, ref.reindex(ids).to_numpy())
                check("4 predictions = build predictions (rows)", ok, f"{where} {name}", len(rows))
            # 5 out-of-fold
            s = stored_oof[(stored_oof.configuration == spec.configuration) & (stored_oof.target == t)].set_index(["key", "encoding"])
            r = refit_oof[(refit_oof.configuration == spec.configuration) & (refit_oof.target == t)].set_index(["key", "encoding"])
            ok = len(s) == len(r) and r.index.equals(s.index.unique()) and np.array_equal(r.fold, s.fold.reindex(r.index)) \
                and np.array_equal(r.predicted, s.predicted.reindex(r.index))
            check("5 out-of-fold folds and predictions (rows)", ok, where, len(r))
        # 6 margins
        def q(oof):
            o = oof[oof.configuration == spec.configuration]
            return calibrate.q90(calibrate.log_errors(*(o[o.target == t] for t in ("F", "s"))))
        mine_q, their_q = q(refit_oof), q(stored_oof)
        stored_m = json.loads((stored / "margins.json").read_text())["log_error"]
        refit_m = json.loads((folder / "margins.json").read_text())
        for t in ("F", "s"):
            where = f"{spec.configuration} {t}"
            check("6 q90 = q90 of the stored oof.csv (full precision)", mine_q[t] == their_q[t], f"{where}: {mine_q[t]!r} vs {their_q[t]!r}")
            check("6 q90 %.6g = margins.json = params.csv", float(store.ROUNDING % mine_q[t]) == stored_m[t] == params.loc[spec.configuration, f"e_{t}_q90"]
                  == refit_m["log_error"][t] and refit_m["log_error_full"][t] == mine_q[t], where)
        # 7 manifests
        check("7 refit files intact", store.verify(folder) == [], spec.configuration)
        check("7 refit inputs current", store.inputs_current(folder, args.features) == [], spec.configuration)
        mine_man, conv = store.manifest(folder), store.manifest(stored)
        check("7 fingerprints = the converted manifest's", conv is not None and mine_man is not None
              and mine_man["inputs"]["targets"] == conv["inputs"]["targets"]
              and mine_man["inputs"]["feature_set"] == conv["inputs"]["feature_set"], spec.configuration)
        print(f"{spec.configuration}: checked", flush=True)
    # 4 the run's planning inputs, 6 the run's margins
    models, confs, master = store.load_models(args.refit), list(portfolio.configurations()), datasets.instances()
    check("4 refit models loaded with manifests", all(isinstance(x, store.CheckedModel) for x in models.values()), "load_models")
    mine = timing.margin_table(store.load_margins(args.refit), confs)
    proto = common.protocol()["waterfill"]["margins"]
    for c, conf in enumerate(confs):
        check("6 refit margins = protocol.json", tuple(map(float, mine[c])) == tuple(proto[conf]), conf)
    for split in common.SPLITS:
        names = (common.RUN / split / "instances.txt").read_text().split()
        F_hat, s_hat = timing.run_predict(models, confs, names, [master[x]["pool"] for x in names], features=args.features)
        F_hat, s_hat = (np.array([float("%.17g" % v) for v in x.ravel()]).reshape(x.shape) for x in (F_hat, s_hat))
        est = common.read_csv(common.RUN / split / "estimates/estimates.csv")
        est = est[est.arm == "lgbm_huber"].set_index(["instance", "configuration"])
        for c, conf in enumerate(confs):
            ref = est.reindex(pd.MultiIndex.from_arrays([names, [conf] * len(names)]))
            check(f"4 estimates F_hat, s_hat ({split}; instance x configuration)",
                  np.array_equal(F_hat[:, c], ref.F_hat_ms.to_numpy()) and np.array_equal(s_hat[:, c], ref.s_hat_ms.to_numpy()),
                  f"{conf}", len(names))
    for w in n:
        print(f"  {w:62s} {n[w] - bad[w]:>8d} / {n[w]:<8d}" + (f"  FIRST DIFFERENCE: {first[w]}" if bad[w] else ""))
    failed = any(bad.values())
    print("GATE TIMING FIT", "FAIL" if failed else "PASS")
    if tmp is not None:
        tmp.cleanup()
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
