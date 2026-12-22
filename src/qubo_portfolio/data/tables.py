"""Reading a stored CSV table with every float exactly as written."""
from pathlib import Path
from typing import Any

import pandas as pd


def read_exact(path: Path | str, **kw: Any) -> pd.DataFrame:
    """pandas.read_csv with its round-trip float parser (the default parser can differ from the written value in the last bit)."""
    options: dict[str, Any] = {"float_precision": "round_trip", **kw}
    return pd.read_csv(path, **options)
