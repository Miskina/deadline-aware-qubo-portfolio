"""Problem instances as QUBO coefficients: E(x) = sum_i q_i x_i + sum_{i<j} w_ij x_i x_j over x in {0, 1}^n.

A Max-Cut graph of MQLib (a zip holding <name>.txt: a line "n m", then one line "u v [weight]" per edge) becomes the QUBO with
J_uv = weight / 2 on both halves (the last line wins for a repeated pair), Q = 4 J and h = -4 rowsum(J) in float32, nodes indexed by
first appearance; a generated instance (.npz) holds Q (CSR, both halves) and h. In both, q = diag(Q) + h and w_ij = Q_ij + Q_ji.
"""
import io
import zipfile
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from .. import paths
from . import layout


def _maxcut_qubo(text):
    lines = [s for s in map(str.strip, text) if s and s.lstrip()[0] != "#"]
    n, _ = (int(x, 10) for x in lines[0].split(" "))
    index, rows, cols, vals = {}, [], [], []
    for line in lines[1:]:
        parts = line.split(" ")
        u, v = int(parts[0]), int(parts[1])
        weight = float(parts[2]) if len(parts) == 3 else 1
        rows.append(index.setdefault(u, len(index)))
        cols.append(index.setdefault(v, len(index)))
        vals.append(weight / 2.0)
    i, j, w = np.asarray(rows, np.int64), np.asarray(cols, np.int64), np.asarray(vals, np.float32)
    r, c, v = np.stack([i, j], axis=1).ravel(), np.stack([j, i], axis=1).ravel(), np.repeat(w, 2)
    _, first = np.unique((r * n + c)[::-1], return_index=True)
    keep = len(r) - 1 - first
    J = sp.csr_array((v[keep], (r[keep], c[keep])), shape=(n, n), dtype=np.float32)
    J.sort_indices()
    h = (-4 * np.asarray(J.astype(np.float64).sum(axis=1))).astype(np.float32).ravel()
    return (4 * J).astype(np.float32).astype(np.float64), h.astype(np.float64)


def matrix(pool: str, instance: str, data: Path = paths.DATA) -> tuple[sp.csr_array, np.ndarray]:
    """(Q, h) of an instance as the paper's run read them (float64)."""
    file = data / layout.path("instance", pool, instance)
    if pool == "mqlib":
        with zipfile.ZipFile(file) as z, z.open(f"{instance}.txt") as f:
            return _maxcut_qubo(io.TextIOWrapper(f, encoding="utf8"))
    d = np.load(file, allow_pickle=False)   # numeric arrays only (the unused object array `meta` is never read)
    Q = sp.csr_array((d["Q_data"], d["Q_indices"], d["Q_indptr"]), shape=tuple(d["Q_shape"]))
    return Q, np.asarray(d["h"], np.float64)


def coefficients(pool: str, instance: str, data: Path = paths.DATA) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(q (n,), i, j, w): the linear terms and the nonzero couplings i < j."""
    Q, h = matrix(pool, instance, data)
    Q = sp.csr_array(Q, dtype=np.float64)
    q = np.asarray(h, np.float64) + Q.diagonal()
    U = sp.coo_array(sp.triu(Q, k=1) + sp.triu(Q.T, k=1))
    keep = U.data != 0
    return q, U.row[keep].astype(np.int64), U.col[keep].astype(np.int64), U.data[keep]
