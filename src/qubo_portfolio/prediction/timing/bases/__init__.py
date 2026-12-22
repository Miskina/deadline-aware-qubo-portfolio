"""The frozen base of a timing model: log t-hat = base + correction (paper, Sec. 4.1). Two kinds: `linear.LinearBase` (bSB, dSB,
tabu, the FPGA) and `sa_layout.LayoutBase` (SA, whose cost depends on its memory layout)."""
from typing import Protocol

import numpy as np
import pandas as pd


class Base(Protocol):
    def log_ms(self, target: str, rows: pd.DataFrame) -> np.ndarray: ...   # log of the base's t in ms, target "F" or "s", per row

    def layout(self, n: np.ndarray, m: np.ndarray, density: np.ndarray) -> np.ndarray: ...   # "csr" or "full" per instance
