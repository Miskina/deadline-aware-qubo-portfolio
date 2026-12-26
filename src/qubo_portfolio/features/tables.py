"""The features of the paper's instances as tables, laid out as data/processed/features (about half a minute with 6 processes).

    python -m qubo_portfolio.features.tables results/paper_full/features [--instances results/paper_full/instances] [--workers 8]

writes, in a new folder:
    qubo/{mqlib,generated}.csv       what the forest and the kNN read, of the paper's 4,154 instances; every digit
    graph_metrics/generated.csv      MQLib's metrics of the generated instances, for the call-time models; 6 digits, as MQLib prints them
    hot_share/hot_share.csv          SA's hot_share of every instance with a measured SA call, 10 digits
The call-time models are fitted on the rounded values: with more digits they come out slightly different.

--instances: a folder made by qubo_portfolio.instances.generate, read instead of the stored generated instances. The Max-Cut graphs are
MQLib's (scripts/download_mqlib.py --training). Not computed here and always read from data/: the metrics MQLib publishes for its graphs,
the FPGA's two counts, and how long an extraction takes, which was measured."""
import argparse
import time
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .. import paths
from ..data import datasets, instances, layout
from ..data.tables import read_exact
from . import columns
from .extract import CALL_TIMES, PERFORMANCE, extract
from .groups import Values
from .problem import Problem

MEASURED_KEY = {"mqlib": "mqlib", "generated": "native_set_a_n1000"}    # a pool's name in the measurements and in hot_share.csv
EXACT, METRICS, SHARE = "%.17g", "%.6g", "%.10g"


@dataclass(frozen=True)
class Job:
    """One instance and what is computed of it."""
    pool: str
    name: str
    performance: bool             # for the forest and the kNN; hot_share always, the metrics for every generated instance
    generated: Path               # the folder of the generated instances
    content: str | None           # a generated instance's hash in the settings table


def with_measured_sa_calls(data: Path = paths.DATA) -> dict[str, str]:
    """{instance: pool} of every instance with a measured call of a configuration whose model reads hot_share, of any split."""
    from ..fitting.timing import fit, training_data     # the fits name their measurements and their inputs
    out: dict[str, str] = {}
    for spec in fit.RUN_FITS:
        if columns.HOT_SHARE[0] in (*spec.F.extras, *spec.s.extras):
            for split in training_data.SPLITS:
                rows = training_data.training_rows(spec.description, spec.measured_as, split, spec.steps, data=data)
                out |= dict(zip(rows.instance, rows.pool))
    return dict(sorted(out.items()))


def needed(data: Path = paths.DATA) -> dict[str, str]:
    """{instance: pool}: every instance whose features a model is fitted or checked on, the paper's among them."""
    master = datasets.instances()
    return with_measured_sa_calls(data) | {n: master[n]["pool"] for n in datasets.names("paper")}


def of_instance(job: Job) -> Values:
    if job.pool == "mqlib":
        given = instances.matrix(job.pool, job.name)
        if not job.performance:
            return extract(Problem(*given), ("hot_share",))
        return extract(Problem(*instances.matrix_in_double(job.pool, job.name), given), (*PERFORMANCE, "hot_share"))
    Q, h = instances.matrix(job.pool, job.name, generated=job.generated)
    if instances.content_sha256(Q, h) != job.content:
        raise ValueError(f"{job.name}: not the instance of the settings table")
    return extract(Problem(Q, h), (*PERFORMANCE, *CALL_TIMES) if job.performance else CALL_TIMES)


def jobs(folder: Path) -> list[Job]:
    """Every instance to compute, those with the largest files first; stops if a file is missing."""
    generated, settings = (folder / p.relative_to(paths.INSTANCES) for p in (paths.GENERATED_INSTANCES, paths.GENERATED_GENERATOR))
    pools, paper = needed(), set(datasets.names("paper"))
    file = {n: paths.DATA / layout.path("instance", p, n) if p == "mqlib" else generated / f"{n}.npz" for n, p in pools.items()}
    if missing := [n for n in pools if not file[n].exists()]:
        graphs = sum(pools[n] == "mqlib" for n in missing)
        raise SystemExit(f"{len(missing)} instances are missing (e.g. {missing[0]}), {graphs} of them Max-Cut graphs of MQLib"
                         + (": get those with scripts/download_mqlib.py --training" if graphs else f": expected in {generated}"))
    content = dict(read_exact(settings)[["instance_id", "content_sha256"]].itertuples(index=False))
    out = [Job(p, n, n in paper, generated, content.get(n)) for n, p in pools.items()]
    return sorted(out, key=lambda j: -file[j.name].stat().st_size)


def rounded(values: Values, names: tuple[str, ...], digits: str) -> Values:
    return {c: float(digits % values[c]) for c in names}


def metrics_table(rows: Mapping[str, Values]) -> pd.DataFrame:
    """The metrics at MQLib's printed digits, and the density by the n and m of these digits."""
    t = pd.DataFrame.from_dict({n: rounded(v, columns.WITH_LINEAR_TERMS, METRICS) for n, v in rows.items()}, orient="index")
    n, m = np.round(np.exp(t.log_n)), np.round(np.exp(t.log_m))
    t["density"] = 2.0 * m / (n * (n - 1))
    t["log_density"] = np.log(t.density)
    return t


def tables(of: Mapping[tuple[str, str], Values]) -> dict[Path, str]:
    """{file under the features folder: its text}, from {(pool, instance): values}."""
    out = {}
    of = dict(sorted(of.items()))
    for pool in layout.POOLS:
        rows = {n: {c: v[c] for c in columns.PERFORMANCE} for (p, n), v in of.items() if p == pool and columns.SIZE[0] in v}
        out[paths.qubo_features(pool)] = pd.DataFrame.from_dict(rows, orient="index").to_csv(index_label="graphname", float_format=EXACT)
    generated = {n: v for (pool, n), v in of.items() if pool == "generated"}
    out[paths.GRAPH_METRICS_GENERATED] = metrics_table(generated).to_csv(index_label="graphname")
    share = {f"{MEASURED_KEY[pool]}:{n}": v["hot_share"] for (pool, n), v in of.items()}
    out[paths.HOT_SHARE] = pd.DataFrame({"hot_share": pd.Series(share).sort_index()}).to_csv(index_label="key", float_format=SHARE)
    return {p.relative_to(paths.FEATURES): text for p, text in out.items()}


def main() -> None:
    from ..evaluation.experiment import provenance
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("folder", type=Path)
    a.add_argument("--instances", type=Path, default=paths.INSTANCES)
    a.add_argument("--workers", type=int, default=8)
    args = a.parse_args()
    if args.folder.exists():
        raise SystemExit(f"{args.folder} exists; nothing is overwritten")
    reads, t0 = provenance.Reads(), time.perf_counter()
    todo = jobs(args.instances.absolute())
    with ProcessPoolExecutor(args.workers) as pool:
        made = tables({(j.pool, j.name): v for j, v in zip(todo, pool.map(of_instance, todo, chunksize=1))})
    record = reads.record()
    single = f"{provenance.shown(args.instances.absolute() / paths.GENERATED_INSTANCES.name)}/"     # the settings table, read too, has their hashes
    record["inputs"] = {name: digest for name, digest in record["inputs"].items() if not name.startswith(single)}
    for part in sorted({name.parent for name in made}):
        provenance.write_files(args.folder / part, {name.name: text for name, text in made.items() if name.parent == part}, record)
    print(f"{len(todo)} instances: {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
