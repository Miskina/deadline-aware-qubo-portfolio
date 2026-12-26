"""The best gap one call of a job can reach within the full deadline at the measured times (evaluation.reference), for every instance of a
split: what the maximum regret is taken against, and the algorithms that win with a single call (Figure 11)."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from typing import Any, cast

import numpy as np
import pandas as pd

from ... import gap
from ...data import portfolio, profiles
from ...scheduling.problem import RANK
from .. import reference
from ..experiment.inputs import StoredRun
from .figures import POOLS
from .maximum_regret import JOB
from .style import DEADLINES

CATEGORIES = ("tabu", "SA", "bSB", "dSB", reference.SEVERAL, reference.ALL)   # Figure 11's


@dataclass(frozen=True, eq=False)
class Reachable:
    """Gaps, one per deadline of DEADLINES."""
    best: Mapping[tuple[str, str], np.ndarray]            # (instance, layout) -> over the layout's configurations
    by_algorithm: Mapping[str, Mapping[str, np.ndarray]]  # instance -> algorithm -> over all its configurations


_shared: dict[str, Any] = {}   # the run, for the forked processes


def _of_instance(name: str) -> tuple[str, dict[str, np.ndarray], dict[str, np.ndarray]]:
    run: Any = _shared["run"]
    pool, i = run.pool[name], run.position[name]
    sets = [run.profile_set[c] for c in run.configurations]
    by_set = {s: profiles.load(pool, s, name, lowest=RANK) for s in dict.fromkeys(sets)}
    values = reference.reachable_values(by_set, sets, gap.bound(pool, name), run.F[i], run.s[i], DEADLINES)
    best = {x: reference.reachable_best(values, np.asarray(portfolio.accepts(x).any(axis=1)), run.v0[i]) for x in run.layouts}
    return name, best, reference.best_by_algorithm(values, [c.split("/")[0] for c in run.configurations])


def reachable(run: StoredRun, workers: int, instances: Sequence[str] | None = None) -> Reachable:
    """Of the run's instances, or of these."""
    _shared["run"] = run
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
        found = list(pool.map(_of_instance, run.names if instances is None else instances, chunksize=4))
    return Reachable({(n, x): v for n, best, _ in found for x, v in best.items()}, {n: a for n, _, a in found})


def of_jobs(r: Reachable, jobs: pd.DataFrame) -> pd.Series:
    """The best reachable gap by (layout, deadline_ms, batch, instance). jobs: the job rows of one method."""
    at = {B: k for k, B in enumerate(DEADLINES)}
    index = pd.MultiIndex.from_frame(cast(pd.DataFrame, jobs[JOB])).sort_values()
    return pd.Series([r.best[n, x][at[B]] for x, B, _, n in index], index)


def winners(r: Reachable, pools: Mapping[str, str], references: Mapping[str, tuple[float, float]]) -> pd.DataFrame:
    """Figure 11: pool, deadline_s, category, instances, share_percent. references: instance -> (gap of the best recorded energy, gap of
    a random assignment); an algorithm within 0.01 points of the lowest job loss wins too."""
    n, total = Counter[tuple[str, int, str]](), Counter(pools[name] for name in r.by_algorithm)
    for name, best in r.by_algorithm.items():
        for k, B in enumerate(DEADLINES):
            n[pools[name], B, reference.winner({a: float(gap.loss(v[k], *references[name])) for a, v in best.items()})] += 1
    rows = [(POOLS[p], B / 1000, c, n[p, B, c], 100 * n[p, B, c] / total[p]) for p in POOLS for B in DEADLINES for c in CATEGORIES]
    return pd.DataFrame(rows, columns=pd.Index(["pool", "deadline_s", "category", "instances", "share_percent"]))
