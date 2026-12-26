"""Which of several equally bad jobs counts as a batch's worst. The rule is the first in the batch's order. For water-filling and the
pairs-first methods the paper took the first in the order of its own files instead, and one row of the table of bootstrap groups depends on
it; that order cannot be computed, so it is read from the paper's stored results."""
from __future__ import annotations

from pathlib import Path
from typing import cast

import pandas as pd

from ...data.tables import read_exact
from ..results.tables import Policy
from ..results.write import FILES

FROM_STORED = ("water_filling", "pairs_first_quality", "pairs_first_modos")   # planners
JOB = ["policy", "layout", "deadline_ms", "batch", "instance"]


def paper_order(jobs: pd.DataFrame, stored: Path) -> pd.DataFrame:
    """The job rows with `source_order` as the paper had it; stored: the folder with the paper's results of the same batches (read for this
    order only)."""
    ours = jobs.policy.map({p: Policy.parse(p).planner not in FROM_STORED for p in jobs.policy.unique()}).to_numpy(bool)
    theirs = read_exact(Path(stored) / FILES["job"], usecols=[*JOB, "source_order"]).set_index(JOB, verify_integrity=True).source_order
    found = theirs.reindex(pd.MultiIndex.from_frame(cast(pd.DataFrame, jobs[JOB]))).to_numpy()
    order = jobs.position.astype("float64").where(ours, found)
    if bool(order.isna().any()):
        raise ValueError(f"{stored}: no order for some of the jobs")
    return jobs.assign(source_order=order.astype("Int64"))
