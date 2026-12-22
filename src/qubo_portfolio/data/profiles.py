"""Profiles: the runs of one algorithm on one instance at every measured iteration count (docs/DATA.md, "Profiles").

A profile file is a float64 matrix, one row per count of the metadata file's `grid` (which starts at 0: row 0 holds the start states),
one column per run in the order the runs were made. `load` returns it with every row sorted; `at` reads it at any N:

    N < 1                      row 0 (the start states)
    a measured count           that row
    between two counts >= 1    linear in log N on the sorted runs (numpy's own log: math.log differs in the last bit)
    beyond the last count      the last row

Reading in this way commutes with keeping only the lowest k runs of every row and with any increasing map of the values (the gap),
up to the order of the floating-point operations (docs/PAPER_VS_CODE.md, "Two readers").
"""
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from .. import paths
from . import layout


@dataclass(frozen=True)
class Profile:
    """grid: the counts (grid[0] = 0); runs: (counts, runs) sorted within each row."""
    grid: np.ndarray
    runs: np.ndarray

    @property
    def end(self) -> int:
        """The last measured count: the profile is flat beyond it."""
        return int(self.grid[-1])

    def lowest(self, k: int) -> "Profile":
        """The same profile with only the k lowest runs of every row."""
        return Profile(self.grid, self.runs[:, :k])

    def map(self, f: Callable[[np.ndarray], np.ndarray]) -> "Profile":
        """The same profile with f applied to every value (f increasing, so the rows stay sorted)."""
        return Profile(self.grid, f(self.runs))


def load(pool: str, algorithm: str, instance: str, lowest: int | None = None, data: Path = paths.DATA) -> Profile:
    """The profile of `algorithm` on `instance`, rows sorted; with `lowest`, only that many lowest runs per row."""
    file = data / layout.path("profile", pool, instance, algorithm)
    grid = np.asarray(json.loads(file.with_suffix(".json").read_text())["grid"], np.int64)
    runs = np.load(file)
    if runs.dtype != np.float64 or runs.shape[0] != len(grid) or grid[0] != 0 or grid[1] != 1 or np.any(np.diff(grid) <= 0):
        raise ValueError(f"{file}: rows {runs.shape} {runs.dtype} do not match the grid, or the grid does not ascend from 0, 1")
    runs = np.sort(runs, axis=1)
    return Profile(grid, runs if lowest is None else np.ascontiguousarray(runs[:, :lowest]))


def at(profile: Profile, N: npt.ArrayLike) -> np.ndarray:
    """The sorted runs at the counts N (any shape of real N >= 0): an array of shape N.shape + (runs,)."""
    q = np.asarray(N, np.float64)
    shape = q.shape
    q = q.ravel()
    counts, rows = profile.grid[1:].astype(np.float64), profile.runs[1:]
    qc = np.clip(q, 1, counts[-1])
    i = np.clip(np.searchsorted(counts, qc, side="right") - 1, 0, len(counts) - 1)
    k = np.minimum(i + 1, len(counts) - 1)
    span = np.log(counts[k]) - np.log(counts[i])
    t = np.where(span > 0, (np.log(qc) - np.log(counts[i])) / np.where(span > 0, span, 1), 0.0)[:, None]
    out = (1 - t) * rows[i] + t * rows[k]
    out = np.where((q < 1)[:, None], profile.runs[0], out)
    return out.reshape(shape + (profile.runs.shape[1],))
