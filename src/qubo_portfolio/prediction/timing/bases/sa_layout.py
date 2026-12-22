"""SA's base: the memory-layout model of the annealer (anneal_auto), CSR or full storage."""
from collections.abc import Mapping
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.special import expit

from ..model import RUNS
from . import Base


class LayoutBase(Base):
    """SA's layout model (anneal_auto): full storage iff n >= dense_min_n and density >= dense_min_density, else CSR.
    s: the kernel per sweep for 1,024 runs; F: overhead + ceil(runs / min(threads, runs)) x initialisation per run.
    The arithmetic follows the run's model term by term (same products, same order), so that it reproduces it bit for bit."""

    def __init__(self, p: Mapping[str, Any]) -> None:
        self.dense_min_n, self.dense_min_density = int(p["split"]["dense_min_n"]), float(p["split"]["dense_min_density"])
        self.threads, self.ref_runs = int(p["threads"]), float(p["ref_runs"])
        ck = p["csr_kernel"]
        self.cache_bytes, self.width, self.bytes_per_nnz = float(ck["cache_bytes"]), float(ck["width"]), float(ck["bytes_per_nnz"])
        self.kernel_ref_runs = float(ck["ref_runs"])
        v = p["vectors"]
        self.csr_kernel, self.full_kernel = np.asarray(v["csr_kernel"], float), np.asarray(v["full_kernel"], float)
        self.csr_overhead, self.full_overhead = np.asarray(v["csr_overhead"], float), np.asarray(v["full_overhead"], float)
        self.init = {False: (np.asarray(v["csr_init"], float), p["csr_init"]), True: (np.asarray(v["full_init"], float), p["full_init"])}

    def layout(self, n: np.ndarray, m: np.ndarray, density: np.ndarray) -> np.ndarray:
        """The storage the solver chooses (select_matrix_storage): full iff n >= dense_min_n and density >= dense_min_density."""
        return np.where((n >= self.dense_min_n) & (density >= self.dense_min_density), "full", "csr")

    def _is_full(self, n: npt.ArrayLike, m: npt.ArrayLike) -> np.ndarray:
        n, m = np.asarray(n), np.asarray(m)
        density = np.where(n > 1, 2 * m / (n * np.maximum(n - 1, 1)), 0.0)
        return (n >= self.dense_min_n) & (density >= self.dense_min_density)

    def _kernel(self, n: npt.ArrayLike, m: npt.ArrayLike, runs: npt.ArrayLike) -> np.ndarray:
        n, m, runs = np.broadcast_arrays(*(np.asarray(x, float) for x in (n, m, runs)))
        nnz = 2 * m
        step = 1 / (1 + np.exp(-(np.log(nnz * self.bytes_per_nnz) - np.log(self.cache_bytes)) / self.width))
        out = (runs / self.kernel_ref_runs) * (np.column_stack([np.ones_like(n), n, nnz, nnz * step]) @ self.csr_kernel)
        full = self._is_full(n, m)
        if full.any():
            nnz = np.asarray(2 * m, float)
            A = np.column_stack([np.ones_like(n), nnz, n * (n - 1) - nnz, n ** 2 * np.log(n)])
            out = np.where(full, (runs / self.ref_runs) * (A @ self.full_kernel), out)
        return out

    @staticmethod
    def _overhead_design(n: npt.ArrayLike, nnz: npt.ArrayLike, runs: npt.ArrayLike, full: bool) -> np.ndarray:
        n, nnz, runs = np.broadcast_arrays(*(np.asarray(v, float) for v in (n, nnz, runs)))
        return np.column_stack([np.ones_like(n), n ** 2 if full else nnz, runs * n])

    def _init_per_run(self, n: npt.ArrayLike, nnz: npt.ArrayLike, full: bool) -> np.ndarray:
        coef, p = self.init[full]
        n, nnz = np.broadcast_arrays(np.asarray(n, float), np.asarray(nnz, float))
        density = np.where(n > 1, nnz / (n * np.maximum(n - 1, 1)), 0.0)
        z = np.log(np.maximum(1 - density, 1e-300)) + float(p["alpha"]) * np.log(n)
        entries = n ** 2 if full else nnz
        return np.column_stack([n, entries, entries * expit((z - np.log(float(p["r0"]))) / float(p["width"]))]) @ coef

    def _fixed(self, n: npt.ArrayLike, m: npt.ArrayLike, runs: npt.ArrayLike) -> np.ndarray:
        full = self._is_full(n, m)
        m2 = 2 * np.asarray(m, float)
        overhead = np.where(full, self._overhead_design(n, m2, runs, True) @ self.full_overhead,
                            self._overhead_design(n, m2, runs, False) @ self.csr_overhead)
        per_run = np.where(self._is_full(n, m), self._init_per_run(n, m2, True), self._init_per_run(n, m2, False))
        runs = np.asarray(runs, float)
        return overhead + np.ceil(runs / np.minimum(self.threads, runs)) * per_run

    def log_ms(self, target: str, rows: pd.DataFrame) -> np.ndarray:
        n, m = rows["n"], rows["m"]
        if target == "s":
            return np.log(np.asarray(self._kernel(n, m, RUNS), float))
        return np.log(np.asarray(self._fixed(n, m, rows["num_samples"]), float))
