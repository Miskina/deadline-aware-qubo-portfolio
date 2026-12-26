"""What the paper's tables, figures, numbers and conclusions read from a results folder, results/<version>: the common tables of its five
experiments (main, double_load, oracle, objectives, live). Every method must have run on exactly the batches of datasets/. Losses are batch
losses, %, unless said otherwise."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pandas as pd

from .. import double_load
from ..export import MAIN_TABLE, METHOD_OF, METHODS
from ..results import write
from ..results.run import LIVE
from ..results.tables import RESULT, Policy, wide
from ..results.validation import LAYOUTS, THREE, check_observations, planned
from . import comparison_tables
from .contrasts import OBSERVATION, worst_jobs
from .style import CHOSEN

SPLITS = ("validation", "test")
BEST_PLAN = Policy("oracle", timing="measured").id
OBJECTIVES = ("1 E[max] several", "2 E[max] one", "3 A several plain", "4 A several", "5 A one", "6 B several", "7 B one", "4f A several, search free", "6f B several, search free")
ON_CLOCK = f"live_{LIVE['on_clock']}"                                        # the live runs with the decision within the deadline
LIVE_RUNS = {ON_CLOCK: "loss_live", f"{ON_CLOCK}_simulated": "loss_sim"}


@dataclass(frozen=True, eq=False)
class Inputs:
    losses: pd.DataFrame              # test, (layout, deadline_ms, batch) x (29 methods, single best solver, oracle)
    validation_batches: pd.DataFrame  # the 29 methods on validation as batch rows (results.tables)
    jobs: pd.DataFrame                # test, job rows of the 29 methods
    families: pd.Series               # test, family of the chosen method's worst job
    picks: Mapping[tuple[str, float], str]   # (layout, deadline_ms) -> algorithm of the single best solver
    calls: pd.DataFrame               # test, the chosen method's planned calls: layout, deadline_ms, batch, instance, device, configuration, N
    validation_calls: pd.DataFrame
    double: Mapping[str, pd.DataFrame]   # split -> (layout, deadline_ms, batch) x six methods, two jobs per device
    oracle: pd.DataFrame              # test, the best possible plans: loss, solver_loss, bound, stopped
    objectives: pd.DataFrame          # validation: factor (jobs per device), layout, budget_ms, batch and a column per variant
    live: Mapping[str, pd.DataFrame]  # split -> (layout, deadline_ms, batch) x (loss_live, loss_sim, late_ms), the decision within the deadline


def _chosen_calls(folder: Path) -> pd.DataFrame:
    c = write.read_calls(folder)
    c = c.loc[c.policy == METHODS[CHOSEN].id].rename(columns={"planned": "N"})
    return cast(pd.DataFrame, c[[*OBSERVATION, "instance", "device", "configuration", "N"]]).reset_index(drop=True)


def _main(folder: Path, split: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(batch rows, job rows, batch losses by method) of the main comparison."""
    batches, jobs, manifest = write.read(folder)
    check_observations(batches, planned("batches", split, 1, LAYOUTS), [p.id for p in METHODS.values()], f"main comparison, {split}")
    return batches, jobs, wide(batches, {m: (manifest.run, p.id) for m, p in METHODS.items()})


def _double(folder: Path, split: str) -> pd.DataFrame:
    batches, jobs, _ = write.read(folder)
    check_observations(batches, planned("double_batches", split, double_load.FACTOR, THREE), [METHODS[m].id for m in MAIN_TABLE], f"two jobs per device, {split}")
    return double_load.losses(jobs.assign(method=jobs.policy.map(METHOD_OF)))


def _oracle(folder: Path) -> pd.DataFrame:
    batches = write.read(folder)[0]
    check_observations(batches, planned("batches", "test", 1, LAYOUTS), [BEST_PLAN], "best possible plans")
    both = batches.merge(write.read_extra(folder), on=RESULT, validate="one_to_one")
    return cast(pd.DataFrame, both.set_index(OBSERVATION)[["loss", "solver_loss", "bound", "stopped"]]).sort_index()


def _objectives(folder: Path) -> pd.DataFrame:
    batches = write.read(folder)[0]
    check_observations(batches, {**planned("batches", "validation", 1, THREE), **planned("double_batches", "validation", 2, THREE)}, OBJECTIVES, "objectives study")
    keys = {"workload": "factor", "layout": "layout", "deadline_ms": "budget_ms", "batch": "batch"}
    return batches.pivot(index=list(keys), columns="policy", values="loss").sort_index().rename_axis(index=keys, columns=None).reset_index()


def _live(folder: Path, split: str) -> pd.DataFrame:
    batches, extra = write.read(folder)[0], write.read_extra(folder)
    batches = batches.loc[batches.protocol == "on_clock"]
    check_observations(batches, planned("live", split, 1, THREE), LIVE_RUNS, f"live runs, {split}", policy="run")
    losses = batches.pivot(index=OBSERVATION, columns="run", values="loss").sort_index()
    late = extra.loc[(extra.protocol == "on_clock") & (extra.run == ON_CLOCK)].set_index(OBSERVATION, verify_integrity=True).late_ms.sort_index()
    if not late.index.equals(losses.index):
        raise ValueError(f"live runs, {split}: the end of other batches than those with a loss")
    return pd.DataFrame({**{name: losses[run] for run, name in LIVE_RUNS.items()}, "late_ms": late})


def read(results: Path) -> Inputs:
    main = Path(results) / "main"
    v_batches, _, V = _main(main / "validation", "validation")
    _, jobs, T = _main(main / "test", "test")
    oracle, picks = _oracle(Path(results) / "oracle/test"), comparison_tables.single_best_picks(V)
    return Inputs(comparison_tables.with_bounds(T, picks, cast(pd.Series, oracle.loss)), v_batches, jobs, cast(pd.Series, worst_jobs(jobs, CHOSEN).worst_family), picks,
                  _chosen_calls(main / "test"), _chosen_calls(main / "validation"), {s: _double(Path(results) / "double_load" / s, s) for s in SPLITS}, oracle,
                  _objectives(Path(results) / "objectives/validation"), {s: _live(Path(results) / "live" / s, s) for s in SPLITS})
