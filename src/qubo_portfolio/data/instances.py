"""Problem instances as QUBO coefficients: E(x) = sum_i q_i x_i + sum_{i<j} w_ij x_i x_j over x in {0, 1}^n.

A Max-Cut graph of MQLib (a zip holding <name>.txt: a line "n m", then one line "u v [weight]" per edge) becomes the QUBO with
J_uv = weight / 2 on both halves (the last line wins for a repeated pair), Q = 4 J and h = -4 rowsum(J) in float32, nodes indexed by
first appearance; a generated instance (.npz) holds Q (CSR, both halves) and h. In both, q = diag(Q) + h and w_ij = Q_ij + Q_ji.
This is what the solvers are given. `matrix_in_double` is the same problem as the features read it: double precision, and a graph's
nodes numbered as in its file (the last digits of a sum depend on both).
"""
import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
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


def _maxcut_qubo_in_double(text: bytes) -> tuple[sp.csr_array, np.ndarray]:
    lines = io.BytesIO(text)
    n, m = map(int, next(s for s in map(bytes.strip, lines) if s and not s.startswith(b"#")).split())
    edges = pd.read_csv(io.BytesIO(lines.read()), sep=r"\s+", header=None, names=["u", "v", "w"], comment="#",
                        dtype={"u": np.int64, "v": np.int64, "w": np.float64})   # pandas' fast parser, as the stored features were made
    u, v, w = edges.u.to_numpy() - 1, edges.v.to_numpy() - 1, edges.w.fillna(1.0).to_numpy()
    i, j = np.minimum(u, v), np.maximum(u, v)
    if len(edges) != m or (i == j).any() or len(np.unique(i * n + j)) != m:
        raise ValueError(f"{len(edges)} edges where the header says {m}, a loop or a repeated pair")
    h = -2.0 * (np.bincount(i, weights=w, minlength=n) + np.bincount(j, weights=w, minlength=n))
    return sp.csr_array(sp.coo_array((np.r_[2 * w, 2 * w], (np.r_[i, j], np.r_[j, i])), shape=(n, n))), h


def _generated(file: Path) -> tuple[sp.csr_array, np.ndarray]:
    d = np.load(file, allow_pickle=False)   # numeric arrays only (the unused object array `meta` is never read)
    Q = sp.csr_array((d["Q_data"], d["Q_indices"], d["Q_indptr"]), shape=tuple(d["Q_shape"]))
    return Q, np.asarray(d["h"], np.float64)


def _file(pool: str, instance: str, data: Path, generated: Path | None) -> Path:
    file = data / layout.path("instance", pool, instance)
    return file if generated is None or pool != "generated" else generated / file.name


def matrix(pool: str, instance: str, data: Path = paths.DATA, generated: Path | None = None) -> tuple[sp.csr_array, np.ndarray]:
    """(Q, h) of an instance as the paper's run read them (float64). `generated`: another folder with the generated instances."""
    file = _file(pool, instance, data, generated)
    if pool == "mqlib":
        with zipfile.ZipFile(file) as z, z.open(f"{instance}.txt") as f:
            return _maxcut_qubo(io.TextIOWrapper(f, encoding="utf8"))
    return _generated(file)


def matrix_in_double(pool: str, instance: str, data: Path = paths.DATA, generated: Path | None = None) -> tuple[sp.csr_array, np.ndarray]:
    """(Q, h) of an instance in double precision, the variables numbered as in its file."""
    file = _file(pool, instance, data, generated)
    if pool == "mqlib":
        with zipfile.ZipFile(file) as z:
            return _maxcut_qubo_in_double(z.read(f"{instance}.txt"))
    return _generated(file)


def content_sha256(Q: sp.csr_array, h: np.ndarray) -> str:
    """The hash of a generated instance's numbers, as its settings table records it."""
    digest = hashlib.sha256()
    for a, kind in ((Q.indptr, np.int64), (Q.indices, np.int64), (Q.data, np.float64), (h, np.float64)):
        digest.update(np.ascontiguousarray(a, kind).tobytes())
    return digest.hexdigest()


def effective(Q: sp.csr_array, h: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(q (n,), i, j, w): the linear terms and the nonzero couplings i < j."""
    Q = sp.csr_array(Q, dtype=np.float64)
    q = np.asarray(h, np.float64) + Q.diagonal()
    U = sp.coo_array(sp.triu(Q, k=1) + sp.triu(Q.T, k=1))
    keep = U.data != 0
    return q, U.row[keep].astype(np.int64), U.col[keep].astype(np.int64), U.data[keep]


def coefficients(pool: str, instance: str, data: Path = paths.DATA) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """`effective` of a stored instance."""
    return effective(*matrix(pool, instance, data))
