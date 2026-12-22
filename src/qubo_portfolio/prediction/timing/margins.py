"""The margins of a configuration's call-time model: 1 + delta = 1 + max(0, expm1(q90 of the out-of-fold log errors
log(measured / predicted))), per target. A value beside the model, not wrapped around it: the planners read the point estimates
and the margins separately, and the planned time of a call of N iterations, F-hat (1 + delta_F) + N s-hat (1 + delta_s), is
computed in one place, `Batch.planned_ms`."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


def margins_of(log_errors: npt.ArrayLike) -> np.ndarray:
    """1 + max(0, expm1(q90 of log(measured / predicted))), elementwise."""
    return 1 + np.maximum(np.expm1(np.asarray(log_errors, float)), 0.0)


@dataclass(frozen=True)
class Margins:
    """1 + delta_F and 1 + delta_s of one configuration."""
    F: float
    s: float

    @classmethod
    def of(cls, log_error_F: float, log_error_s: float) -> "Margins":
        m = margins_of(np.array([log_error_F, log_error_s], float))
        return cls(float(m[0]), float(m[1]))


def table(margins: Mapping[str, Margins], configurations: Sequence[str]) -> np.ndarray:
    """(configurations, 2): 1 + delta_F, 1 + delta_s, in the given order (`Batch.margins`)."""
    return np.array([[margins[c].F, margins[c].s] for c in configurations], float)
