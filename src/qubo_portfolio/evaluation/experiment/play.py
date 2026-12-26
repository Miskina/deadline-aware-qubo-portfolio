"""Planning and simulating every batch of an experiment, in parallel, and the tables of the outcome.

A `Setting` is a cell of the experiment; `plans(setting, number, jobs)` gives the attempts at one batch: per policy the batch it saw, the
plan it made and what else is to be kept. Every attempt is launched, cut at the deadline, read and scored in the same way."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from dataclasses import dataclass, field
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ...data import datasets
from ...execution import simulate
from ...scheduling.problem import Batch, Planned
from ...scheduling.sequencing import LaunchOrder
from ..loss import batch_rows, job_loss
from ..results.tables import RESULT, frame
from ..results.validation import Batches, Jobs, Setting
from .inputs import StoredRun, Truth

CHUNK = 4   # batches per task
CALL = ("position", "device", "place", "configuration", "planned", "launched", "read")   # of a kept call
SOURCE = "planned and simulated here"


@dataclass(frozen=True)
class Attempt:
    policy: str
    batch: Batch                                       # as the planner saw it, with its B'
    planned: Planned
    extra: dict[str, Any] = field(default_factory=dict)   # the experiment's own columns
    order: str = "gap_first"                              # in which its values are read (inputs.Truth)


Plans = Callable[[Setting, int, Jobs], Iterable[Attempt]]
Outcomes = dict[tuple[Setting, int], dict[str, dict[str, Any]]]   # (cell, batch) -> policy -> planning_ms, values, calls, extra


def outcome(a: Attempt, run: StoredRun, truth: Truth) -> dict[str, Any]:
    """The attempt launched with the measured times and read on the stored profiles; the values per job in the batch's order; the
    calls (CALL) device by device in the order of launch."""
    done = simulate.run(LaunchOrder().schedule(a.planned.plan, a.batch), a.batch, run.measured(a.batch))
    values = simulate.values(done, a.batch, truth.reader(a.batch, a.order))
    position, place = {j: p for p, j in enumerate(a.batch.jobs)}, Counter()
    calls = []
    for e in done:
        calls.append([position[e.job], e.call.device, place[e.call.device], e.call.configuration, e.call.N, e.N_launched, e.N_read])
        place[e.call.device] += 1
    return {"planning_ms": a.batch.planning_ms, "values": [float(values[j]) for j in a.batch.jobs],
            "calls": calls, "extra": a.extra}


_play: Callable[[Setting, int], dict[str, dict[str, Any]]]   # set before the processes are forked, which inherit it


def _chunk(task: tuple[Setting, list[int]]) -> dict[int, dict[str, dict[str, Any]]]:
    return {b: _play(task[0], b) for b in task[1]}


def cell_key(made_with: str, split: str, c: Setting, members: Iterable[Jobs]) -> str:
    """What a kept cell must have been made from: the code, data and models (`made_with`), and its own batches, jobs in their order."""
    return hashlib.sha256(json.dumps([made_with, split, list(c), [list(jobs) for jobs in members]], default=int).encode()).hexdigest()


def play(plans: Plans, batches: Batches, run: StoredRun, truth: Truth, parts: Path, made_with: str, workers: int) -> Outcomes:
    """Every batch of every cell. Finished cells are kept under `parts` with their key, so a stopped run goes on where it was."""
    global _play

    def one(c: Setting, b: int) -> dict[str, dict[str, Any]]:
        return {a.policy: outcome(a, run, truth) for a in plans(c, b, batches[c][b])}
    _play = one
    parts.mkdir(parents=True, exist_ok=True)
    out: Outcomes = {}
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
        for i, (c, members) in enumerate(batches.items(), 1):
            file = parts / f"{c.workload}_{c.layout}_{c.deadline_ms}.json"
            kept = json.loads(file.read_text()) if file.exists() else {}
            key = cell_key(made_with, run.split, c, members)
            if kept.get("key") != key:
                numbers = range(len(members))
                found = {b: r for part in pool.map(_chunk, [(c, list(numbers[a:a + CHUNK])) for a in numbers[::CHUNK]]) for b, r in part.items()}
                kept = {"key": key, "batches": [found[b] for b in numbers]}
                temporary = file.with_suffix(".part")
                temporary.write_text(json.dumps(kept))
                temporary.replace(file)
            out.update({(c, b): r for b, r in enumerate(kept["batches"])})
            print(f"  {i}/{len(batches)} {c.workload}x {c.layout} {c.deadline_ms} ms: {len(members)} batches", flush=True)
    return out


def rows(outcomes: Outcomes, batches: Batches) -> Iterator[tuple[tuple[Setting, int, str], Jobs, dict[str, Any]]]:
    for (c, b), by in outcomes.items():
        for policy, o in by.items():
            yield (c, b, policy), batches[c][b], o


def tables(outcomes: Outcomes, batches: Batches, study: str, split: str, run: str, families: Mapping[str, str],
           references: Mapping[str, tuple[float, float]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(batch rows, job rows, extra rows) of the outcomes: the schema of results.tables, and the experiment's own columns by result."""
    def key(c: Setting, b: int, policy: str) -> dict[str, Any]:
        return dict(study=study, protocol="simulated", split=split, workload=c.workload, layout=c.layout, deadline_ms=c.deadline_ms, batch=b, run=run,
                    policy=policy)
    jobs = pd.DataFrame([{**key(*k), "position": p, "instance": n, "value": v, **counts([c for c in o["calls"] if c[0] == p])}
                         for k, members, o in rows(outcomes, batches) for p, (n, v) in enumerate(zip(members, o["values"]))])
    planned = pd.DataFrame([{**key(*k), "planning_ms": o["planning_ms"]} for k, _, o in rows(outcomes, batches)])
    extra = pd.DataFrame([{**key(*k), **o["extra"]} for k, _, o in rows(outcomes, batches)])
    return *scored(jobs, planned, families, references, SOURCE), extra


def counts(calls: list[list[Any]]) -> dict[str, Any]:
    """The job columns that count a job's calls."""
    planned, launched, read = zip(*(c[-3:] for c in calls)) if calls else ((), (), ())
    return {"planned_calls": len(calls), "launched_calls": sum(n >= 0 for n in launched), "read_calls": sum(n >= 0 for n in read),
            "resized": sum(0 <= n != m for m, n in zip(planned, launched)), "fallback": not any(n >= 0 for n in read)}


def call_table(outcomes: Outcomes, batches: Batches, study: str, split: str, run: str) -> pd.DataFrame:
    """One row per planned call, device by device in the order of launch."""
    out = pd.DataFrame([(study, "simulated", split, *c[:2], c.deadline_ms, b, run, policy, members[x[0]], *x)
                        for (c, b, policy), members, o in rows(outcomes, batches) for x in o["calls"]], columns=pd.Index([*RESULT, "instance", *CALL]))
    return frame(out, "call")


def scored(jobs: pd.DataFrame, planned: pd.DataFrame, families: Mapping[str, str], references: Mapping[str, tuple[float, float]],
           source: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(batch rows, job rows) from the jobs' values: the losses, and the batch's loss from its worst job. `planned`: planning_ms by result."""
    master, r = datasets.instances(), np.array([references[n] for n in jobs.instance])
    jobs = frame(jobs.assign(best=r[:, 0], random=r[:, 1], loss=job_loss(jobs.value, r[:, 0], r[:, 1]), pool=[master[n]["pool"] for n in jobs.instance],
                       family=jobs.instance.map(families), source=source, precision=0), "job")
    b = batch_rows(jobs).merge(planned[[*RESULT, "planning_ms"]], on=RESULT, validate="one_to_one").assign(source=source, precision=0)
    return frame(b.drop(columns="worst_instance"), "batch"), jobs
