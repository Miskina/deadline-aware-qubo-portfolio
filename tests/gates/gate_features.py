"""Gate of the features computed by this repository against the stored tables, exact.

    .venv/bin/python tests/gates/gate_features.py FOLDER

FOLDER (python -m qubo_portfolio.features.tables): the 74 features of the paper's 4,154 instances = the stored numbers; hot_share of the
4,393 instances with a measured SA call and MQLib's metrics of the 2,129 generated ones = the stored text (10 and 6 digits), so the
call-time models read the same numbers. Last, the inputs of a fit are checked: without one graph's hot_share the fit of SA stops."""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from qubo_portfolio import paths
from qubo_portfolio.data import datasets, layout
from qubo_portfolio.features import columns, tables
from qubo_portfolio.fitting.timing import fit
from qubo_portfolio.prediction import performance

PAPER, WITH_SA_CALLS, GENERATED = 4154, 4393, 2129
REMOVED = "g000022"
failed = False


def check(what: str, same: int, of: int) -> None:
    global failed
    failed |= same != of or not of
    print(f"  {what:58s} {same:>7d} / {of:<7d}" + ("" if same == of and of else "  DIFFERENT"))


def text(path: Path, key: str) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index(key, verify_integrity=True)


def equal_rows(new: pd.DataFrame, stored: pd.DataFrame) -> int:
    return int((new == stored.reindex(index=new.index, columns=new.columns)).all(axis=1).sum())


def performance_features(folder: Path) -> None:
    print("the features of the forest and the kNN")
    names, master = datasets.names("paper"), datasets.instances()
    pools, read = [master[n]["pool"] for n in names], list(columns.PERFORMANCE)
    new, stored = (performance.quality_features(names, pools, features=f)[read].to_numpy(float) for f in (folder, None))
    same = new == stored
    for pool in layout.POOLS:
        rows = np.array(pools) == pool
        check(f"{pool}: values", int(same[rows].sum()), int(rows.sum()) * len(read))
    check("instances with all 74 equal", int(same.all(axis=1).sum()), PAPER)


def call_time_features(folder: Path) -> None:
    print("the features of the call-time models")
    share, stored = (text(paths.feature_table(paths.HOT_SHARE, f), "key") for f in (folder, None))
    wanted = {f"{tables.MEASURED_KEY[pool]}:{n}" for n, pool in tables.with_measured_sa_calls().items()}
    check("hot_share: instances with a measured SA call", len(wanted & set(share.index)), WITH_SA_CALLS)
    check("hot_share", equal_rows(share, stored), WITH_SA_CALLS)
    metrics, stored = (text(paths.feature_table(paths.GRAPH_METRICS_GENERATED, f), "graphname") for f in (folder, None))
    read = [c for c in stored.columns if not c.endswith("_time") and c != "extraction_failed"]
    check("MQLib's metrics: columns, in order", sum(a == b for a, b in zip(metrics.columns, read)), len(read))
    check("MQLib's metrics of the generated instances", equal_rows(metrics, stored) if list(metrics.columns) == read else 0, GENERATED)


def a_fit_without_one_graph(folder: Path) -> None:
    print(f"the inputs of a fit without the hot_share of {REMOVED}")
    sa, bsb = (next(s for s in fit.RUN_FITS if s.configuration == c) for c in ("SA/CPU", "bSB/CPU"))
    with tempfile.TemporaryDirectory() as scratch:
        less = Path(scratch) / "features"
        shutil.copytree(folder, less)
        table = paths.feature_table(paths.HOT_SHARE, less)
        lines = table.read_text().splitlines(keepends=True)
        kept = [x for x in lines if not x.startswith(f"mqlib:{REMOVED},")]
        check("rows removed", len(lines) - len(kept), 1)
        table.write_text("".join(kept))
        try:
            fit.prepare_configuration(sa, features=less)
            stopped = False
        except ValueError as problem:
            stopped = REMOVED in str(problem) and "hot_share" in str(problem)
        check("SA, which reads it, stops and names it", int(stopped), 1)
        check("bSB, which does not, is prepared", len(fit.prepare_configuration(bsb, features=less)), 2)


if __name__ == "__main__":
    new_folder = Path(sys.argv[1]).resolve()
    for part in (performance_features, call_time_features, a_fit_without_one_graph):
        try:
            part(new_folder)
        except (ValueError, OSError) as problem:      # an instance, a column or a file that is not there
            print(f"  STOPPED: {problem}")
            failed = True
    print("GATE FEATURES", "FAIL" if failed else "PASS")
    sys.exit(failed)
