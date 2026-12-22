"""What the one-call baselines read (paper, Sec. 5 "Baselines"; design note 16): the planned N of a call and the predicted value
of the longest call that fits B'.

The run capped the planned N of greedy, job by job and the single-algorithm queues at the last measured count of the instance's
OWN profile (`pipeline.job_steps` -> `steps`; DEPARTURES F1, information a planner may not see). `own_length_cap=True` keeps
that rule (as run), `own_length_cap=False` is the corrected one; the own ends come in as an argument (`OwnEnd`), never from
this package.
"""
from collections.abc import Callable
from typing import Protocol, runtime_checkable

import numpy as np

from ..problem import Batch, Prediction
from ..shared import longest_call

OwnEnd = Callable[[str, str], int]   # (job, configuration) -> the last measured count of the job's own profile


def planned_n(batch: Batch, j: int, c: int, budget: float, own_end: int | None = None) -> int:
    """The longest call of job j on configuration index c within `budget` on the margined timing, floor(max((budget -
    F-hat (1 + delta_F)) / (s-hat (1 + delta_s)), 0)); with own_end, at most it (F1, as run)."""
    n = longest_call(budget, batch.setup_ms(j, c), batch.iteration_ms(j, c))
    return n if own_end is None else min(n, int(own_end))


def own_end_of(own_end: OwnEnd | None, own_length_cap: bool, job: str, configuration: str) -> int | None:
    """The cap of a call's N: the job's own profile end under the run's rule, None under the corrected one."""
    if not own_length_cap:
        return None
    if own_end is None:
        raise ValueError("own_length_cap=True (as run) needs the instances' own profile ends (own_end)")
    return own_end(job, configuration)


@runtime_checkable
class PointPrediction(Prediction, Protocol):
    """A prediction that also gives the point values the one-call baselines compare: per job and configuration the predicted
    value of one call of the longest N that fits B' (`planned_n` without a cap)."""

    def point_values(self, batch: Batch) -> np.ndarray: ...   # (jobs, configurations)


def point_values(batch: Batch, prediction: Prediction) -> np.ndarray:
    """(jobs, configurations): the prediction's own point values (the run's arithmetic, prediction/point.py), else q-hat at the
    longest call that fits B' (the same quantity up to q-hat's rounding to 10 decimals)."""
    if isinstance(prediction, PointPrediction):
        return np.asarray(prediction.point_values(batch), float)
    out = np.empty((len(batch.jobs), len(batch.configurations)))
    for j, job in enumerate(batch.jobs):
        for c, conf in enumerate(batch.configurations):
            out[j, c] = prediction.value(job, conf).values(planned_n(batch, j, c, batch.planning_ms))[-1]
    return out


def masked(batch: Batch, values: np.ndarray) -> np.ndarray:
    """(jobs, configurations, devices): values[j, c] where device d accepts configuration c, else infinity (the run's tensor)."""
    return np.where(batch.accepts[None, :, :], np.asarray(values, float)[:, :, None], np.inf)
