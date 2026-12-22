"""The base of bSB, dSB, tabu and the FPGA: a + b n + c nnz on sparse and a + b n + c n^2 on dense instances."""
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from . import Base

SPARSE_MAX_DENSITY = 0.5  # SB, tabu, FPGA: an instance of density <= 0.5 is stored sparse (the encoding rule of the run)


class LinearBase(Base):
    """a + b n + c nnz (sparse) or a + b n + c n^2 (dense), floored at 1e-9 ms; six coefficients, sparse terms first."""

    def __init__(self, p: Mapping[str, Any]) -> None:
        self.coef = np.asarray(p["coefficients"], float)

    def log_ms(self, target: str, rows: pd.DataFrame) -> np.ndarray:
        n, nnz = rows["n"].to_numpy(float), rows["nnz"].to_numpy(float)
        dense = (rows["layout"] == "full").to_numpy()
        A = np.column_stack([np.where(dense, 0, 1), np.where(dense, 0, n), np.where(dense, 0, nnz),
                             np.where(dense, 1, 0), np.where(dense, n, 0), np.where(dense, n ** 2, 0)]).astype(float)
        return np.log(np.maximum(A @ self.coef, 1e-9))

    def layout(self, n: np.ndarray, m: np.ndarray, density: np.ndarray) -> np.ndarray:
        """Storage by the encoding rule: sparse (CSR) when density <= 0.5."""
        return np.where(density <= SPARSE_MAX_DENSITY, "csr", "full")
