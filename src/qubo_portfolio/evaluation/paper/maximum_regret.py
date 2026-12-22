"""The paper's maximum regret (App. C): a job's regret is the gap it reports minus the best one its layout can reach within the full
deadline with one call at the measured times (`reference.reachable_best`); a batch counts its largest. Gap units, not a loss.
A regret is negative where several calls beat the best single one; it is kept."""
from __future__ import annotations

from collections.abc import Mapping
from typing import cast

import pandas as pd

from ..results.tables import Policy
from ..statistics import weighting
from .style import CHOSEN, DEADLINES, MAIN, RULE, SECONDS, STATIC, bold, row, tabular

JOB = ["layout", "deadline_ms", "batch", "instance"]


def batch_regrets(jobs: pd.DataFrame, references: pd.Series, methods: Mapping[str, Policy]) -> pd.DataFrame:
    """(layout, deadline_ms, batch) x method: the largest job regret. jobs: job rows of the results tables; references: the best
    reachable gap by (layout, deadline_ms, batch, instance)."""
    out = {}
    for m, policy in methods.items():
        gaps = cast(pd.Series, jobs.loc[jobs.policy == policy.id].set_index(JOB, verify_integrity=True).value.sort_index())
        if not gaps.index.equals(references.index):
            raise ValueError(f"{m}: other jobs than the references")
        out[m] = (gaps - references).groupby(level=JOB[:3]).max()
    return pd.DataFrame(out)


def reductions(R: pd.DataFrame) -> pd.Series:
    """Per deadline how much lower the chosen policy's mean maximum regret is than the static portfolio's, %."""
    M = weighting.layout_mean(R)
    return cast(pd.Series, 100 * (1 - M[CHOSEN] / M[STATIC]))


def table(R: pd.DataFrame) -> str:
    M, less, rows = 1000 * weighting.layout_mean(R), reductions(R), []
    for m, name in MAIN.items():
        cells = [name, *(f"{M.at[B, m]:.4f}" for B in DEADLINES)]
        rows.append(row(bold(cells) if m == CHOSEN else cells))
    rows += [RULE, row([r"Chosen vs.\ static, reduction (\%)", *(f"{less[B]:.1f}" for B in DEADLINES)])]
    return tabular("lrrrrr", [rf"Policy & {SECONDS} \\"], rows)
