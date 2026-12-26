"""Makes the paper's generated instances again, from the settings and seeds in design.py (about 10 s with 8 processes).

    python -m qubo_portfolio.instances.generate results/paper_full/instances [--workers 8]

writes, in a new folder laid out as data/raw/instances:
    generated/<name>.npz                  Q (CSR, both halves, zero diagonal) and h; E(x) = x'Qx + h'x
    metadata/generated_generator.csv      the settings and a few statistics of every instance, and the hash of its Q and h
"""
import argparse
import dataclasses
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .. import paths
from ..data.instances import content_sha256
from . import connectivity
from .couplings import couplings
from .design import Settings, design
from .linear_terms import linear_terms

VERSION = "native-qubo-v1 (2026-10-20)"    # as recorded in the stored files


def build(s: Settings) -> tuple[sp.csr_array, np.ndarray, dict[str, Any]]:
    """(Q, h, statistics) of one instance."""
    rng, n = np.random.default_rng(s.instance_seed), s.n_nodes
    connect = connectivity.of_shape if s.family_kind == "graphon" else connectivity.of_family
    i, j, u, parameters = connect(s.family, n, s.level, rng)
    half = couplings(s.weight_magnitude, s.sign_mode, i, j, u, rng)      # Q_ij = Q_ji
    w, m = 2 * half, len(i)
    h = linear_terms(s.field_mode, n, i, j, w, u, rng)
    Q = sp.csr_array(sp.coo_array((np.r_[half, half], (np.r_[i, j], np.r_[j, i])), shape=(n, n)))
    Q.sort_indices()
    return Q, h, dict(n_edges=m, density=2 * m / (n * (n - 1)), mean_degree=2 * m / n,
                      max_degree=int(np.bincount(np.r_[i, j], minlength=n).max()) if m else 0,
                      neg_share=float((half < 0).mean()) if m else float("nan"),
                      C_Q=float(np.abs(h).sum() + np.abs(w).sum()), L_triv=float(np.minimum(h, 0).sum() + np.minimum(w, 0).sum()),
                      params_json=connectivity.as_json(parameters))


def write(folder: Path, s: Settings) -> dict[str, Any]:
    """Writes one instance; returns its row of the settings table."""
    Q, h, statistics = build(s)
    meta = np.array([json.dumps(dataclasses.asdict(s) | {"version": VERSION})], dtype=object)
    np.savez_compressed(folder / f"{s.instance_id}.npz", Q_data=Q.data, Q_indices=Q.indices.astype(np.int64),
                        Q_indptr=Q.indptr.astype(np.int64), Q_shape=np.asarray(Q.shape, np.int64), h=h, meta=meta)
    return dataclasses.asdict(s) | statistics | dict(content_sha256=content_sha256(Q, h), file=f"instances/{s.instance_id}.npz",
                                                     has_linear_h=bool(np.any(h != 0)))


def generate(folder: Path, settings: list[Settings], workers: int) -> pd.DataFrame:
    """Writes the instances and their table under a new folder; returns the table."""
    if folder.exists():
        raise SystemExit(f"{folder} exists; nothing is overwritten")
    files, table = (folder / f.relative_to(paths.INSTANCES) for f in (paths.GENERATED_INSTANCES, paths.GENERATED_GENERATOR))
    files.mkdir(parents=True)
    table.parent.mkdir()
    with ProcessPoolExecutor(workers) as pool:
        rows = pd.DataFrame(list(pool.map(partial(write, files), settings, chunksize=4)))
    rows.to_csv(table, index=False)
    return rows


def main() -> None:
    from ..evaluation.experiment import provenance
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("folder", type=Path)
    a.add_argument("--workers", type=int, default=8)
    args = a.parse_args()
    reads, t0 = provenance.Reads(), time.perf_counter()
    rows = generate(args.folder, design(), args.workers)
    provenance.write_manifest(args.folder / paths.GENERATED_GENERATOR.parent.name, reads.record())
    print(f"{len(rows)} instances: {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
