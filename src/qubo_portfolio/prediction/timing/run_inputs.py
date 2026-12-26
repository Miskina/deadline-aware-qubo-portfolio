"""REPRODUCTION ONLY: the timing models' inputs AS THE PAPER'S RUN BUILT
THEM, from outside tables (MQLib's info file for n and m, whose edge count includes zero-weight edges; the 72 MQLib graph
metrics; hot_share; the FPGA's streamed work). They exist only to reproduce the stored predictions; the rerun replaces them with
sizes and features computed from the QUBO by this repository's own code."""
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ... import paths
from ...data.tables import require_finite, require_unique
from .model import CallTimeModel, TimingModel, predict

RUN_DROP = ("n", "m", "extraction_failed", "_error")


def _run_metrics(path: Path, key_column: str, prefix: str) -> pd.DataFrame:
    x = pd.read_csv(path)
    x[key_column] = x[key_column].astype(str).str.replace(".zip", "", regex=False)
    x = x.set_index(key_column)
    x = x.loc[:, [c for c in x.columns if not c.endswith("_time") and c not in RUN_DROP]]
    x.index = prefix + x.index
    require_unique(x.index, path)
    return x


def run_sizes(names: Sequence[str], pools: Sequence[str], data: Path = paths.DATA) -> pd.DataFrame:
    """n and m per instance as the run took them: MQLib's info file for the Max-Cut instances (m counts zero-weight edges too),
    the generator's manifest (n_nodes, n_edges) for the generated ones."""
    info = pd.read_csv(paths.within(data, paths.MQLIB_INFO))
    meta = {"mqlib:" + f.removesuffix(".zip"): (n, m) for f, n, m in zip(info.fname, info.n, info.m)}
    gen = pd.read_csv(paths.within(data, paths.GENERATED_GENERATOR))
    meta.update({f"generated:{i}": (n, e) for i, n, e in zip(gen.instance_id, gen.n_nodes, gen.n_edges)})
    keys = [f"{p}:{x}" for x, p in zip(names, pools)]
    return pd.DataFrame({"n": [meta[k][0] for k in keys], "m": [meta[k][1] for k in keys]})


def run_features(names: Sequence[str], pools: Sequence[str], data: Path = paths.DATA, features: Path | None = None) -> pd.DataFrame:
    """The timing models' features per instance as the run read them (pandas' default float parser): the 72 MQLib graph metrics
    of the Max-Cut graph or of the generated instance's coupling graph, without their times; deg_cv = deg_stdev / deg_mean; SA's
    hot_share; the FPGA's streamed work (fpga_vectors, fpga_n_pad). What an instance has no value for is NaN: a model checks its own columns.
    `features`: the folder of the generated instances' metrics and of hot_share, by default the stored one; the other two tables are
    measured or published and always the stored ones."""
    f = pd.concat([_run_metrics(paths.within(data, paths.GRAPH_METRICS_MQLIB), "graphname", "mqlib:"),
                   _run_metrics(paths.feature_table(paths.GRAPH_METRICS_GENERATED, features, data), "graphname", "generated:")])
    f["deg_cv"] = f.deg_stdev / f.deg_mean.replace(0, np.nan)
    for path in (paths.feature_table(paths.HOT_SHARE, features, data), paths.within(data, paths.FPGA_STREAMED_WORK)):
        x = pd.read_csv(path)
        x["key"] = x.key.str.replace("native_set_a_n1000:", "generated:", regex=False)
        x = x.set_index("key")
        require_unique(x.index, path)
        f = f.join(x)
    keys = [f"{p}:{x}" for x, p in zip(names, pools)]
    out = f.reindex(keys).reset_index(drop=True)
    out.attrs["feature_set"] = "run_graph_metrics"   # the name the timing models' manifests record
    return out


def run_predict(models: Mapping[str, CallTimeModel], configurations: Sequence[str], names: Sequence[str], pools: Sequence[str],
                data: Path = paths.DATA, features: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(F-hat, s-hat) of the run's planning: every configuration on the instances, from run_sizes and run_features, the instances
    of a split predicted together in the run's order. Stops if an instance lacks an input that one of these models reads."""
    table = run_features(names, pools, data, features)
    for c in configurations:
        model = models[c]
        if isinstance(model, TimingModel):
            read = dict.fromkeys(x for t in (model.F, model.s) for x in t.columns if x in table)
            require_finite(table, list(read), names, f"the call times of {c}")
    return predict(models, configurations, run_sizes(names, pools, data), table)
