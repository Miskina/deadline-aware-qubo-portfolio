"""A QUBO in memory, E(x) = x'Qx + h'x over x in {0, 1}^n (Q symmetric, both halves stored), and the form the features read."""
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import scipy.sparse as sp

from ..data import instances

Matrix = tuple[sp.csr_array, np.ndarray]     # (Q, h)


@dataclass(frozen=True, eq=False)
class Form:
    """E(x) = sum_i q_i x_i + sum_{i<j} w_ij x_i x_j: the linear terms and the nonzero couplings."""
    q: np.ndarray
    i: np.ndarray
    j: np.ndarray
    w: np.ndarray

    @property
    def n(self) -> int:
        return len(self.q)

    def over_couplings(self, values: np.ndarray) -> np.ndarray:
        """(n,): per variable the sum of `values` (one per coupling) over its couplings."""
        return np.bincount(self.i, weights=values, minlength=self.n) + np.bincount(self.j, weights=values, minlength=self.n)


@dataclass(frozen=True, eq=False)
class Problem:
    """`given`: (Q, h) as the solvers get them, if they number the variables otherwise or round the coefficients differently from
    single precision of (Q, h)."""
    Q: sp.csr_array
    h: np.ndarray
    given: Matrix | None = None

    @cached_property
    def form(self) -> Form:
        return Form(*instances.effective(self.Q, self.h))

    @cached_property
    def as_solved(self) -> Matrix:
        """(Q, h) rounded to single precision, as float64."""
        Q, h = self.given or (self.Q, self.h)
        Q = sp.csr_array(sp.csr_array(Q, dtype=np.float32), dtype=np.float64)
        Q.sort_indices()
        return Q, np.asarray(h, np.float32).astype(np.float64)
