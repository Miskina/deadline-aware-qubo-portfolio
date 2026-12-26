"""Reading a stored CSV table with every float exactly as written, and checking that a table holds what is needed of it."""
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def read_exact(path: Path | str, **kw: Any) -> pd.DataFrame:
    """pandas.read_csv with its round-trip float parser (the default parser can differ from the written value in the last bit)."""
    options: dict[str, Any] = {"float_precision": "round_trip", **kw}
    return pd.read_csv(path, **options)


def require_unique(keys: pd.Index, table: Path) -> None:
    """Stops if an instance has two rows."""
    if not keys.is_unique:
        raise ValueError(f"{table}: {keys[keys.duplicated()][0]} occurs twice")


def require_finite(table: pd.DataFrame, columns: Sequence[str], names: Sequence[str], reader: str) -> None:
    """Stops unless every row (one per name) has a finite value in each of the columns, which `reader` needs."""
    if absent := [c for c in columns if c not in table]:
        raise ValueError(f"{reader}: no column {', '.join(absent)}")
    values = table[list(columns)].to_numpy(float)
    if len(values) != len(names):
        raise ValueError(f"{reader}: {len(values)} rows of inputs for {len(names)} instances")
    if (bad := ~np.isfinite(values)).any():
        row, column = np.argwhere(bad)[0]
        raise ValueError(f"{reader}: {int(bad.any(axis=1).sum())} of {len(names)} instances lack an input, "
                         f"e.g. {names[row]} has no finite {columns[column]}")
