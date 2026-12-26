"""The rows a timing model is fitted on: per configuration, the measured set-up F and time per iteration s of
every (instance, encoding) of the measurement runs that a data set description (datasets/timing_*.json) names, with the sizes
and the encoding as measured, the instance's split, and the instance features of a named feature set.

Three kinds of run, told apart by their files:
    fit.csv                  the m2 solve server: F and s fitted per instance over step counts (F_direct_ms, s_direct_ms)
    trials.csv with fname    SA (C++): F = 1000 (elapsed - native wall + init / workers), s = 1000 (native wall - init /
                             workers) / sweeps x 1024 / runs, median over the repeats
    trials.csv with variant  SB, tabu, FPGA: F = 1000 median(F_s), s = median(s_ms)
A (configuration, instance, encoding) measured by two runs is taken from the first one the description lists.
Rows keep the key as measured (`mqlib:`, `native_set_a_n1000:`): the out-of-fold folds hash it.
"""
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ... import paths
from ...data.tables import read_exact
from ...prediction.timing.run_inputs import run_features

SPLITS_MAXCUT = paths.SPLITS_MAXCUT          # {train,valid,test}.txt, duplicate_graphs.csv
SPLITS_GENERATED = paths.SPLITS_GENERATED   # {train,valid,test}.txt

KIND_POOL = {"mqlib": "mqlib", "native_set_a_n1000": "generated"}   # kind in the measured key -> pool
SA_KIND = {"mqlib": "mqlib", "native_a": "native_set_a_n1000"}      # an SA run's folder name -> kind
VARIANT = {"bSB": "ballistic", "dSB": "discrete", "tabu": "tabu"}   # algorithm -> the SB runner's variant
RUNS = 1024
SPARSE_MAX_DENSITY = 0.5
SPLITS = ("train", "valid", "test")
COLUMNS = ["key", "kind", "pool", "instance", "encoding", "layout", "production", "n", "m", "nnz", "density", "num_samples",
           "steps", "F_ms", "s_ms", "run"]


def frame(x: object) -> pd.DataFrame:
    """x, which pandas types loosely, as the DataFrame it is."""
    if not isinstance(x, pd.DataFrame):
        raise TypeError(f"expected a DataFrame, got {type(x).__name__}")
    return x


def _sa(run: str, t: pd.DataFrame, steps: int | None) -> pd.DataFrame:
    kind = SA_KIND[Path(run).name]
    t = t.assign(instance=[re.sub(r"(\.zip|\.npz)$", "", Path(f).name) for f in t.fname])
    init_wall_s = t.initialization_seconds_sum / t.workers
    overhead_s = t.elapsed_seconds - t.native_wall_seconds
    t = t.assign(F_ms=1000 * (overhead_s + init_wall_s),
                 s_ms=1000 * (t.native_wall_seconds - init_wall_s) / t.num_sweeps * 1024 / t.num_samples)
    g = t.groupby(["instance", "n", "m", "density", "layout", "num_samples", "num_sweeps"], as_index=False)
    c = frame(g.agg(s_ms=("s_ms", "median"), F_ms=("F_ms", "median")))
    if steps is not None:
        c = frame(c[c.num_sweeps == steps])
    return c.assign(kind=kind, key=kind + ":" + c.instance, encoding=c.layout, production=True, steps=c.num_sweeps)


def _sb(t: pd.DataFrame, variant: str, steps: int | None) -> pd.DataFrame:
    t = frame(t[t.variant == variant])
    keys = ["key", "kind", "n", "m", "density", "encoding", "num_samples", "num_steps"]
    g = t.groupby(keys, as_index=False)
    c = frame(g.agg(F_ms=("F_s", lambda x: 1000 * x.median()), s_ms=("s_ms", "median")))
    rule = c.encoding == np.where(c.density <= SPARSE_MAX_DENSITY, "sparse", "dense")
    if "production" in t:
        raw = t.groupby(keys).production.first().reindex(pd.MultiIndex.from_frame(frame(c[keys]))).to_numpy()
        c["production"] = pd.Series(raw, index=c.index).where(pd.notna(raw), rule).astype(bool)
    else:
        c["production"] = rule.astype(bool)
    if steps is not None:
        c = frame(c[c.num_steps == steps])
    return c.assign(layout=np.where(c.encoding == "dense", "full", "csr"), steps=c.num_steps)


def _server(f: pd.DataFrame, measured_as: str) -> pd.DataFrame:
    f = frame(f[f.registry_configuration == measured_as])
    return pd.DataFrame(dict(key=f.key, kind=f.kind, encoding=f.encoding, layout=f.encoding, production=True, n=f.n, m=f.m,
                             density=f.density, num_samples=RUNS, steps=f.steps, F_ms=f.F_direct_ms, s_ms=f.s_direct_ms))


def read_run(run: str, measured_as: str, steps: int | None, data: Path = paths.DATA) -> pd.DataFrame:
    """One measurement run's rows of the configuration `measured_as` (its name inside the run's files), step filter `steps`
    (None: every count; tabu measures each instance at its own)."""
    folder = Path(data) / run
    if (folder / "fit.csv").exists():
        c = _server(read_exact(folder / "fit.csv"), measured_as)
    else:
        t = pd.read_csv(folder / "trials.csv")
        c = _sa(run, t, steps) if "fname" in t else _sb(t, VARIANT[measured_as.split("/")[0]], steps)
    c = c.assign(run=run, nnz=2 * c.m)
    c["instance"] = c.key.str.split(":", n=1).str[1]
    c["pool"] = c.kind.map(KIND_POOL)
    return frame(c[COLUMNS]).reset_index(drop=True)


def measurements(runs: Sequence[str], measured_as: str, steps: int | None | Mapping[str, int | None],
                 data: Path = paths.DATA) -> pd.DataFrame:
    """Every (instance, encoding) of the runs, the first listed run winning; sorted by (key, encoding). `steps`: one filter for
    every run, or one per run (a run missing from the mapping takes every count)."""
    per_run = steps if isinstance(steps, Mapping) else {r: steps for r in runs}
    c = pd.concat([read_run(r, measured_as, per_run.get(r), data) for r in runs], ignore_index=True)
    c = c.drop_duplicates(["key", "encoding"])
    return c.sort_values(["key", "encoding"], kind="mergesort").reset_index(drop=True)


def _split_lists(folder: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in SPLITS:
        for x in (folder / f"{name}.txt").read_text().split():
            if x in out:
                raise ValueError(f"{folder}: {x} is in two splits")
            out[x] = name
    return out


def split_of(keys: Sequence[str], data: Path = paths.DATA) -> np.ndarray:
    """train / valid / test / train_twin (a Max-Cut training graph identical to a held-out one) / unsplit, per measured key."""
    maxcut = _split_lists(paths.within(data, SPLITS_MAXCUT))
    groups = pd.read_csv(paths.within(data, SPLITS_MAXCUT) / "duplicate_graphs.csv")
    held = groups.groupby("group").split.transform(lambda s: (s != "train").any())
    maxcut.update({x: "train_twin" for x in groups[(groups.split == "train") & held].instance})
    split = {"mqlib": maxcut, "native_set_a_n1000": _split_lists(paths.within(data, SPLITS_GENERATED))}
    out = []
    for k in keys:
        kind, instance = k.split(":", 1)
        out.append(split.get(kind, {}).get(instance, "unsplit"))
    return np.array(out, dtype=object)


def description(name: str) -> dict:
    """datasets/<name>.json, a timing description: sources (and base_sources) per configuration."""
    import json
    d = json.loads((paths.DATASETS / f"{name}.json").read_text())
    if d.get("name") != name or "sources" not in d:
        raise ValueError(f"{name}.json is not a timing description")
    return d


def training_rows(name: str, measured_as: str, split: str, steps: int | None, production_only: bool = False,
                  data: Path = paths.DATA) -> pd.DataFrame:
    """The rows of one split of the configuration `measured_as` from the description's `sources`, Max-Cut and generated
    instances only. `production_only`: only the encoding the solver uses (the run kept both where both were measured)."""
    c = measurements(description(name)["sources"][measured_as], measured_as, steps, data)
    c = frame(c[c.kind.isin(list(KIND_POOL)) & (split_of(list(c.key), data) == split)])
    if production_only:
        c = frame(c[c.production])
    return c.reset_index(drop=True)


def base_rows(name: str, measured_as: str, order: Sequence[tuple[str, int | None]], data: Path = paths.DATA) -> pd.DataFrame:
    """The synthetic rows of the description's `base_sources` of the configuration (the runs behind a linear base). `order`:
    (text, steps) groups; a run belongs to the first group whose text its name contains, takes that step count, and the groups'
    order decides which run wins a twice-measured instance. Every run must belong to a group."""
    runs = description(name)["base_sources"][measured_as]
    group: dict[str, int] = {}
    for r in runs:
        hit = [i for i, (text, _) in enumerate(order) if text in Path(r).name]
        if not hit:
            raise ValueError(f"{name} {measured_as}: base run {r} is in no group of {order}")
        group[r] = hit[0]
    ranked = sorted(runs, key=lambda r: group[r])
    c = measurements(ranked, measured_as, {r: order[group[r]][1] for r in runs}, data)
    return frame(c[c.kind == "synthetic"]).reset_index(drop=True)


def finite(rows: pd.DataFrame, target: str) -> pd.DataFrame:
    """The rows whose target was measured."""
    return frame(rows[np.isfinite(rows[f"{target}_ms"].to_numpy(float))]).reset_index(drop=True)


# ------------------------------------------------------------------ feature sets

@dataclass(frozen=True)
class FeatureSet:
    """A named table of instance features: `table(rows, data, features)` one row per row of `rows`, named in attrs["feature_set"];
    `files` the files it is read from under paths.DATA, `computed` those of a features folder (None: the stored one)."""
    name: str
    table: Callable[[pd.DataFrame, Path, Path | None], pd.DataFrame]
    files: tuple[Path, ...]
    computed: tuple[Path, ...]
    reproduction_only: bool


def _run_graph_metrics(rows: pd.DataFrame, data: Path = paths.DATA, features: Path | None = None) -> pd.DataFrame:
    f = run_features(list(rows.instance), list(rows.pool), data, features)
    f.attrs["feature_set"] = "run_graph_metrics"
    return f


FEATURE_SETS = {"run_graph_metrics": FeatureSet(
    "run_graph_metrics", _run_graph_metrics,
    (paths.GRAPH_METRICS_MQLIB, paths.FPGA_STREAMED_WORK), (paths.GRAPH_METRICS_GENERATED, paths.HOT_SHARE), reproduction_only=True)}
EXTRAS = ("deg_cv", "hot_share", "fpga_vectors", "fpga_n_pad")   # columns a model takes only when its spec names them
ENGINEERED = ("log_n", "log_nnz", "log_n2lnn", "density_eng", "full")


def model_columns(table_columns: Sequence[str], extras: Sequence[str], target: str) -> tuple[str, ...]:
    """The booster's inputs: the engineered size terms (log runs for F), then the table's columns without the extras the spec
    does not name and without names the size terms already have (the metrics' own log_n)."""
    eng = ENGINEERED + (("log_runs",) if target == "F" else ())
    feats = [c for c in table_columns if (c not in EXTRAS or c in extras) and c not in eng]
    return eng + tuple(feats)
