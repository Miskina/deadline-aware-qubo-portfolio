"""The series of Figures 8 and 9: how the batch loss changes between two policies, percentage points. The paper made both figures from the
losses of its export, eight digits; so do we."""
from __future__ import annotations

from typing import cast

import pandas as pd

from ..export import PRECISION
from ..statistics import weighting
from ..statistics.bootstrap_as_run import cluster_interval
from .style import CHOSEN, DEADLINES, EMPTY, GREEDY, LAYOUTS, STATIC, WATER_FILLING, of

PANELS = {"a": (STATIC, CHOSEN), "b": (GREEDY, WATER_FILLING), "c": (WATER_FILLING, CHOSEN)}
NAMES = {STATIC: "static portfolio", GREEDY: "greedy assignment", WATER_FILLING: "water-filling", CHOSEN: "local search (chosen)"}
STARTS = {CHOSEN: "water-filling start (chosen)", EMPTY: "empty start"}
DIRECTIONS = {"improvement": 1, "deterioration": -1}
METHODS = [STATIC, GREEDY, WATER_FILLING, CHOSEN, EMPTY]


def exported(losses: pd.DataFrame) -> pd.DataFrame:
    """The figures' methods with the export's digits."""
    return cast(pd.DataFrame, losses[METHODS]).map(lambda v: float(f"{v:.{PRECISION['batches']}g}"))


def policy_effects(losses: pd.DataFrame, families: pd.Series) -> pd.DataFrame:
    """Figure 8: the reduction in mean batch loss from the first policy to the second, layouts weighted equally, and its 95 % interval over
    families of the chosen method's worst job."""
    T, rows = exported(losses), []
    for panel, (first, second) in PANELS.items():
        for B in DEADLINES:
            d = cast(pd.Series, (T[first] - T[second]).xs(B, level="deadline_ms", drop_level=False))
            mean = float(weighting.layout_mean(d).iloc[0])
            rows.append((panel, NAMES[first], NAMES[second], B / 1000, mean, *cluster_interval(d, families.reindex(d.index), list(LAYOUTS))))
    return pd.DataFrame(rows, columns=pd.Index(["panel", "first_policy", "second_policy", "deadline_s", "reduction_mean_pp", "interval_low_pp", "interval_high_pp"]))


def paired_changes(losses: pd.DataFrame) -> pd.DataFrame:
    """Figure 9: the share of batches, layouts weighted equally, whose loss is lower (improvement) or higher (deterioration) than under
    water-filling alone by more than each threshold."""
    T, parts = exported(losses), []
    for B in DEADLINES:
        d = T.xs(B, level="deadline_ms", drop_level=False)
        for method, start in STARTS.items():
            for direction, sign in DIRECTIONS.items():
                x, y = weighting.tail_curve(cast(pd.Series, sign * (of(d, WATER_FILLING) - of(d, method))))
                parts.append(pd.DataFrame({"deadline_s": B / 1000, "start": start, "direction": direction, "change_threshold_pp": x, "share_of_batches_percent": y}))
    return pd.concat(parts, ignore_index=True)
