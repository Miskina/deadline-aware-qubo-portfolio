"""The simulated losses behind the paper's tables and numbers, read once: the 29 methods of the export at full precision, the single best
solver, the oracle, the maximum regrets and the study with twice as many jobs."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

import pandas as pd

from ... import paths
from ...data.tables import read_exact
from .. import double_load
from ..export import METHODS
from ..results.methods import read_calls, read_methods
from ..results.run import RUN_ID
from ..results.tables import wide
from ..results.validation import KEY, members
from . import comparison_tables, maximum_regret
from .contrasts import OBSERVATION, worst_jobs
from .style import CHOSEN, MAIN

References = Mapping[str, tuple[float, float]]   # instance -> (gap of the best recorded energy, gap of a random assignment)


@dataclass(frozen=True, eq=False)
class Inputs:
    losses: pd.DataFrame            # test, (layout, deadline_ms, batch) x (29 methods, single best solver, oracle): batch losses, %
    batches: pd.DataFrame           # test, batch rows (results.tables) of the 29 methods
    validation: pd.DataFrame        # the 29 methods on validation
    validation_batches: pd.DataFrame   # the same as batch rows (results.tables)
    jobs: pd.DataFrame              # test, job rows of the 29 methods
    families: pd.Series             # test, family of the chosen method's worst job
    picks: Mapping[tuple[str, float], str]   # (layout, deadline_ms) -> algorithm of the single best solver
    regrets: pd.DataFrame           # test, the main table's methods: maximum regret, gap units
    calls: pd.DataFrame             # test, the chosen method's planned calls
    validation_calls: pd.DataFrame
    double_batches: Mapping[str, pd.DataFrame]   # split -> the same as rows: method, layout, deadline_ms, batch, workload, jobs, loss
    double: Mapping[str, pd.DataFrame]   # split -> (layout, deadline_ms, batch) x six methods: batch losses, %, with 2D jobs


def _wide(batches: pd.DataFrame) -> pd.DataFrame:
    return wide(batches, {m: (RUN_ID, p.id) for m, p in METHODS.items()})


def _chosen_calls(split: str) -> pd.DataFrame:
    c = read_calls(split)
    return c.loc[c.method == CHOSEN].reset_index(drop=True)


def _double(split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(batch rows with their jobs, the losses method by method)."""
    names = {v: k for k, v in double_load.NAMES.items()}
    j = read_exact(paths.DOUBLE_LOAD / split / "jobs.csv.gz")
    j = j.assign(method=j.row.map(names), deadline_ms=j.budget_ms, workload=double_load.FACTOR)
    g = j.groupby(["method", *KEY], sort=False)
    return g.loss.agg(lambda x: x.max(skipna=False)).to_frame().join(members(j, ["method", *KEY])).reset_index(), double_load.losses(j)


def read(test: References, validation: References) -> Inputs:
    batches, jobs, _ = read_methods("test", test)
    v_batches, _, _ = read_methods("validation", validation)
    V = _wide(v_batches)
    oracle = read_exact(paths.ORACLE / "test/batches.csv").rename(columns={"budget_ms": "deadline_ms"}).set_index(OBSERVATION).loss.sort_index()
    picks = comparison_tables.single_best_picks(V)
    double = {s: _double(s) for s in ("validation", "test")}
    r = read_exact(paths.RUN / "test/match/copies_jobs.csv.gz").rename(columns={"budget_ms": "deadline_ms"})
    r = r.loc[(r.model == "et_q_plain") & (r.policy == "cp_Et") & (r.deadline_ms >= 500)]
    reachable = cast(pd.Series, r.set_index(maximum_regret.JOB, verify_integrity=True).reference.sort_index())
    return Inputs(comparison_tables.with_bounds(_wide(batches), picks, oracle), batches, V, v_batches, jobs, worst_jobs(jobs, CHOSEN).worst_family, picks,
                  maximum_regret.batch_regrets(jobs, reachable, {m: METHODS[m] for m in MAIN}), _chosen_calls("test"),
                  _chosen_calls("validation"), {s: rows for s, (rows, _) in double.items()}, {s: losses for s, (_, losses) in double.items()})
