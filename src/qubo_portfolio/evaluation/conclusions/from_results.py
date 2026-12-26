"""Every conclusion of the paper from one results folder."""
from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import partial

from ...fitting.selection import select
from ..export import METHOD_OF
from ..paper.inputs import Inputs
from . import claims


def conclusions(x: Inputs, workers: int) -> list[claims.Conclusion]:
    selected = METHOD_OF[select(x.validation_batches).chosen]
    parts = [partial(claims.joint_planning, x.losses, x.families, selected), partial(claims.several_calls, x.objectives),
             partial(claims.local_search, x.losses, x.families), partial(claims.initial_plan, x.losses, x.families),
             partial(claims.more_jobs, x.losses, x.double["test"]), partial(claims.live_agreement, x.live)]
    with ProcessPoolExecutor(min(workers, len(parts)), multiprocessing.get_context("fork")) as pool:
        return [f.result() for f in [pool.submit(p) for p in parts]]
