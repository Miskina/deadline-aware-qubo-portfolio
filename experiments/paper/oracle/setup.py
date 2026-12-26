"""The setup of the best possible plan (paper, App. B): for every test batch the plan of least batch loss when the measured profiles and
call times are known and deciding takes no time. A lower bound for the methods; no scheduler could make these plans.

The solver has its own input (evaluation.oracle.Job); a plan it finds is then launched and read by the simulator like every other plan, in a
batch whose planned call times are the measured ones."""
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from qubo_portfolio.data import portfolio
from qubo_portfolio.evaluation import oracle
from qubo_portfolio.evaluation.experiment.inputs import StoredRun, Truth
from qubo_portfolio.evaluation.results.tables import Policy
from qubo_portfolio.evaluation.results.validation import LAYOUTS, Batches, Jobs, Setting, planned
from qubo_portfolio.scheduling.problem import Batch, Call, Planned, plan_of

HERE = Path(__file__).parent
STUDY, SPLIT = "oracle", "test"
POLICY = Policy("oracle", timing="measured").id


def all_batches() -> Batches:
    return planned("batches", SPLIT, 1, LAYOUTS)


def known(run: StoredRun, truth: Truth, references: Mapping[str, tuple[float, float]], c: Setting, jobs: Jobs) -> list[oracle.Job]:
    """The jobs as the solver knows them: every configuration on every device whose measured set-up fits the deadline."""
    accepts, out = portfolio.accepts(c.layout), []
    for name in jobs:
        i, pairs = run.position[name], []
        for k, configuration in enumerate(run.configurations):
            F, s = float(run.F[i, k]), float(run.s[i, k])
            if F <= c.deadline_ms:
                profile = truth.gaps[name][run.profile_set[configuration]]
                pairs += [oracle.Pair(profile, int(d), configuration, F, s) for d in np.flatnonzero(accepts[k])]
        out.append(oracle.Job(tuple(pairs), float(run.v0[i]), *references[name]))
    return out


def measured_batch(run: StoredRun, c: Setting, jobs: Jobs) -> Batch:
    """The batch with the measured call times as its planned ones: no margins, the whole deadline."""
    rows = [run.position[n] for n in jobs]
    return Batch(tuple(jobs), run.layouts[c.layout], tuple(run.configurations), portfolio.accepts(c.layout), run.F[rows], run.s[rows],
                 np.ones_like(run.margins), run.granularity, run.v0[rows], float(c.deadline_ms), float(c.deadline_ms))


def as_planned(jobs: Jobs, calls: Sequence[Sequence[tuple[int, str, int, int]]], loss: float) -> Planned:
    """The plan from each job's (device, configuration, iterations, copies)."""
    return Planned(plan_of({n: [Call(d, configuration, N) for d, configuration, N, copies in mine for _ in range(copies)] for n, mine in zip(jobs, calls)}), loss)
