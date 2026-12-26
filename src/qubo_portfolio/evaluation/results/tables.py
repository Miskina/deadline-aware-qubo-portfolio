"""The two result tables of an evaluation and their identity and pairing checks.

Batch rows: one per (observation, policy result). Job rows: one per job of such a result. Keys:

    observation  (study, protocol, split, workload, layout, deadline_ms, batch)
    result       observation + (run, policy)          policy = Policy.id, the full identity (S/G/W/L/E are aliases)
    job          result + (position,)                 the job's original position in the batch (the batch manifest's order)

`jobs` is the ordered membership ("|"-joined instance names): an observation has one membership for every result, and the job rows
of a result, ordered by position, spell it. `workload` = jobs / devices of the layout, computed and checked. Splits are
`validation` / `test`, deadlines integer ms.

Losses are the reported loss in % (gap.py), as they are: a batch's loss is its worst job's.
A value that is not available is missing (NaN, <NA>), never zero. `precision` is the significant digits its source wrote the row's
floats with; 0 = full (round trip). `source_order` is the job's place in its source file within the batch (the historical scripts
broke ties by it)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np
import pandas as pd

from ...data import portfolio

SCHEMA = "qubo-portfolio/results/v1"
SPLITS = {"valid": "validation", "validation": "validation", "test": "test"}
OBSERVATION = ["study", "protocol", "split", "workload", "layout", "deadline_ms", "batch"]
RESULT = [*OBSERVATION, "run", "policy"]
JOB = [*RESULT, "position"]
SEP = "|"

# column -> dtype; keys first
BATCH_COLUMNS: dict[str, str] = {
    "study": "object", "protocol": "object", "split": "object", "workload": "int64", "layout": "object", "deadline_ms": "int64",
    "batch": "int64", "run": "object", "policy": "object",
    "jobs": "object", "n_jobs": "int64", "planning_ms": "float64", "loss": "float64", "worst_position": "Int64",
    "worst_family": "object", "max_regret": "float64", "calls": "Int64", "fallbacks": "Int64", "source": "object", "precision": "int64"}
JOB_COLUMNS: dict[str, str] = {
    **{k: BATCH_COLUMNS[k] for k in RESULT}, "position": "int64",
    "instance": "object", "pool": "object", "family": "object", "value": "float64", "best": "float64", "random": "float64",
    "loss": "float64", "regret": "float64", "planned_calls": "Int64", "launched_calls": "Int64", "read_calls": "Int64",
    "resized": "Int64", "fallback": "boolean", "source_order": "Int64", "source": "object", "precision": "int64"}
CALL_COLUMNS: dict[str, str] = {   # one row per planned call
    **{k: BATCH_COLUMNS[k] for k in RESULT}, "position": "int64", "instance": "object", "device": "int64",
    "place": "Int64",              # the call's place in its device's launch order
    "configuration": "object", "planned": "int64",
    "launched": "Int64",           # iterations at launch, -1: not launched
    "read": "Int64",               # iterations whose draws count, -1: none
    "profile_end": "Int64"}        # where the source cut `read` at the end of the job's stored profile: that end
COLUMNS = {"batch": BATCH_COLUMNS, "job": JOB_COLUMNS, "call": CALL_COLUMNS}
KEYS = {"batch": RESULT, "job": JOB, "call": JOB}
REQUIRED = {"call": ("instance", "device", "configuration", "planned"), "batch": ("jobs", "n_jobs", "loss", "source", "precision"), "job": ("instance", "loss", "source", "precision")}


class TableError(ValueError):
    """A table breaks its identity, coverage or pairing contract."""


@dataclass(frozen=True)
class Policy:
    """A policy's full identity. planner: water_filling, local_search, greedy, independent_by_size, pairs_first_quality,
    pairs_first_modos, queue, static; predictor: forest, knn, training_mean or empty; start: the local search's initial plan
    (water_filling, empty, greedy); transfers: yes / no (local search); search: first_pass = no exchange moves; variant: e.g.
    Módos' reading or a queue's algorithm; timing: the timing arm of the planned times."""
    planner: str
    predictor: str = ""
    start: str = ""
    transfers: str = ""
    search: str = ""
    variant: str = ""
    timing: str = "lgbm_huber"

    @property
    def id(self) -> str:
        return ";".join(f"{f.name}={getattr(self, f.name)}" for f in fields(self) if getattr(self, f.name))

    @classmethod
    def parse(cls, text: str) -> Policy:
        parts = dict(p.split("=", 1) for p in text.split(";") if p)
        unknown = set(parts) - {f.name for f in fields(cls)}
        if unknown or "planner" not in parts:
            raise TableError(f"not a policy identity: {text!r}")
        return cls(**{"timing": "", **parts})


@dataclass
class Manifest:
    """What a pair of tables rests on: run, study, protocol, the sources read with their sha256 and native precision, the columns
    reconstructed from other records, the policies and observations promised (coverage), seeds and notes."""
    run: str
    study: str
    protocol: str
    sources: dict[str, str]
    precision: dict[str, int]
    reconstructed: list[str]
    policies: list[str]
    observations: int
    seeds: dict[str, Any]
    notes: str = ""
    schema: str = SCHEMA
    made: dict[str, Any] = field(default_factory=dict)   # the record of experiment.provenance: files read, code, command


def split_name(s: str) -> str:
    if s not in SPLITS:
        raise TableError(f"unknown split {s!r}")
    return SPLITS[s]


def deadline_ms(seconds: Any) -> np.ndarray:
    """Integer ms of deadlines given in s; refuses a deadline that is not a whole number of ms."""
    ms = np.asarray(seconds, np.float64) * 1000
    out = np.rint(ms)
    if (np.abs(ms - out) > 1e-6).any():
        raise TableError("a deadline is not a whole number of ms")
    return out.astype(np.int64)


def devices(layout: str) -> int:
    return len(portfolio.layouts()[layout])


def workload(n_jobs: int, layout: str) -> int:
    """Jobs per device of the layout; refuses a batch that is not a whole multiple of the devices."""
    d = devices(layout)
    if n_jobs % d:
        raise TableError(f"{n_jobs} jobs on {d} devices of {layout} is no whole workload")
    return n_jobs // d


def frame(rows: pd.DataFrame, kind: str) -> pd.DataFrame:
    """The rows as a table of `kind` (batch / job / call): every column of the schema in order, optional ones missing where absent."""
    columns = COLUMNS[kind]
    extra = set(rows.columns) - set(columns)
    if extra:
        raise TableError(f"{kind} table: unknown columns {sorted(extra)}")
    out = pd.DataFrame(index=rows.index)
    for c, t in columns.items():
        if c in rows:
            out[c] = rows[c].astype(t)
        elif c in KEYS[kind] or c in REQUIRED[kind]:
            raise TableError(f"{kind} table: column {c} is required")
        else:
            out[c] = pd.Series(pd.NA if t != "float64" else np.nan, index=rows.index, dtype=t)
    return out.reset_index(drop=True)


def _duplicates(t: pd.DataFrame, key: list[str], what: str) -> None:
    d = t.duplicated(key, keep=False)
    if d.any():
        raise TableError(f"{what}: {int(d.sum())} rows share a key, e.g. {t.loc[d, key].iloc[0].to_dict()}")


def check_batches(b: pd.DataFrame) -> None:
    """Keys present and unique; splits normalised; jobs and n_jobs agree; workload = jobs / devices; one membership per
    observation (every policy and run saw the same ordered jobs)."""
    if bool(b[RESULT].isna().to_numpy().any()):
        raise TableError("batch rows: a key is missing")
    if not b.split.isin(["validation", "test"]).all():
        raise TableError("batch rows: split names are not normalised")
    _duplicates(b, RESULT, "batch rows")
    n = b.jobs.str.count(re.escape(SEP)) + 1
    if (n != b.n_jobs).any():
        raise TableError("batch rows: n_jobs differs from the membership")
    expected = [workload(k, lay) for k, lay in zip(b.n_jobs, b.layout)]
    if (np.asarray(expected) != b.workload.to_numpy()).any():
        raise TableError("batch rows: a declared workload is not jobs / devices")
    members = b.groupby(OBSERVATION, sort=False).jobs.nunique()
    if (members > 1).any():
        raise TableError(f"batch rows: observation {members[members > 1].index[0]} has different ordered jobs under different results")


def check_calls(c: pd.DataFrame, jobs: pd.DataFrame) -> None:
    """Every call belongs to a job of the job table, and every job of a policy whose calls are listed has as many as its row says."""
    want = jobs.loc[jobs.policy.isin(c.policy.unique())].set_index(JOB).planned_calls
    found = c.groupby([*JOB, "instance"], sort=False).size().reset_index("instance", name="n")
    if len(found.index.difference(want.index)) or (found.instance != jobs.set_index(JOB).instance.reindex(found.index)).any():
        raise TableError("a call of a job that is not in the job table")
    if (found.n.reindex(want.index, fill_value=0) != want).any():
        raise TableError("a job has another number of calls than its row says")


def check_jobs(j: pd.DataFrame) -> None:
    """Keys present and unique; positions 0..n-1 within every result."""
    if bool(j[JOB].isna().to_numpy().any()):
        raise TableError("job rows: a key is missing")
    _duplicates(j, JOB, "job rows")
    g = j.groupby(RESULT, sort=False).position
    if ((g.min() != 0) | (g.max() + 1 != g.size())).any():
        raise TableError("job rows: positions are not 0..n-1 within a batch")


def agree(a: np.ndarray, b: np.ndarray, digits: int) -> np.ndarray:
    """Elementwise: equal (digits 0), or equal when written with `digits` significant digits, or within one unit of b's last digit."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if digits == 0:
        return (a == b) | (np.isnan(a) & np.isnan(b))
    same = np.array([f"{x:.{digits}g}" == f"{y:.{digits}g}" for x, y in zip(a, b)], bool)
    with np.errstate(divide="ignore"):
        unit = 10.0 ** (np.floor(np.log10(np.where(b == 0, 1.0, np.abs(b)))) - digits + 1)
    return same | (np.abs(a - b) <= unit) | (np.isnan(a) & np.isnan(b))


def check_tables(b: pd.DataFrame, j: pd.DataFrame) -> None:
    """Both tables on their own, then their join: one-to-one on the result key; the job rows ordered by position spell the batch's
    membership; the batch loss is the largest job loss at the coarser of the two precisions (exact when both are full)."""
    check_batches(b)
    check_jobs(j)
    jo = j.sort_values([*RESULT, "position"], kind="stable")
    spelled = jo.groupby(RESULT, sort=False).agg(jobs=("instance", SEP.join), job_loss=("loss", "max"),
                                                 missing=("loss", lambda s: s.isna().any()), jp=("precision", "max"))
    m = b.merge(spelled.reset_index(), on=RESULT, how="outer", indicator=True, validate="one_to_one")
    if (m._merge != "both").any():
        r = m[m._merge != "both"].iloc[0]
        raise TableError(f"a result has {'no job rows' if r._merge == 'left_only' else 'job rows but no batch row'}: "
                         f"{r[RESULT].to_dict()}")
    if (m.jobs_x != m.jobs_y).any():
        r = m[m.jobs_x != m.jobs_y].iloc[0]
        raise TableError(f"ordered jobs differ from the batch's membership: {r[RESULT].to_dict()}")
    job_loss = np.where(m.missing, np.nan, m.job_loss)
    bp, jp = m.precision.to_numpy(), m.jp.to_numpy()
    coarse = np.where(bp == 0, jp, np.where(jp == 0, bp, np.minimum(bp, jp)))
    for p in sorted(set(coarse)):
        at = coarse == p
        ok = agree(job_loss[at], m.loss.to_numpy()[at], int(p))
        if not ok.all():
            r = m.loc[at].loc[~ok].iloc[0]
            raise TableError(f"batch loss {r.loss!r} is not its worst job's {r.job_loss!r}: {r[RESULT].to_dict()}")


def select(b: pd.DataFrame, run: str, policy: str) -> pd.DataFrame:
    """The rows of one explicitly chosen arm (run, policy id)."""
    out = b.loc[(b.run == run) & (b.policy == policy)]
    if out.empty:
        raise TableError(f"no rows of run {run!r}, policy {policy!r}")
    return out


def pair(b: pd.DataFrame, first: tuple[str, str], second: tuple[str, str],
         fixed: tuple[str, ...] = ("jobs", "n_jobs")) -> pd.DataFrame:
    """One row per observation of two arms (run, policy id), joined one to one: the observation key, the fixed columns (equal in
    both arms) and loss_first, loss_second. Refuses an observation in one arm only, a duplicate, or a changed fixed input."""
    x, y = select(b, *first), select(b, *second)
    for t, arm in ((x, first), (y, second)):
        _duplicates(t, OBSERVATION, f"arm {arm}")
    m = x.merge(y, on=OBSERVATION, how="outer", suffixes=("_first", "_second"), indicator=True, validate="one_to_one")
    if (m._merge != "both").any():
        r = m[m._merge != "both"].iloc[0]
        raise TableError(f"observation {r[OBSERVATION].to_dict()} is only in the {'first' if r._merge == 'left_only' else 'second'} arm")
    for c in fixed:
        differ = m[f"{c}_first"] != m[f"{c}_second"]
        if differ.any():
            raise TableError(f"fixed input {c} differs between the arms: {m.loc[differ, OBSERVATION].iloc[0].to_dict()}")
    out = pd.DataFrame(m.loc[:, OBSERVATION]).copy()
    for c in fixed:
        out[c] = m[f"{c}_first"]
    out["loss_first"], out["loss_second"] = m.loss_first, m.loss_second
    return out.sort_values(by=OBSERVATION, kind="stable").reset_index(drop=True)


def wide(b: pd.DataFrame, arms: dict[str, tuple[str, str]], value: str = "loss") -> pd.DataFrame:
    """Columns = the named arms, rows = their common observations of ONE (study, protocol, split, workload), indexed by
    (layout, deadline_ms, batch) sorted; every arm must cover exactly the same observations with the same ordered jobs."""
    cols, keys, members, population = {}, None, None, None
    for name, arm in arms.items():
        t = select(b, *arm)
        populations = set(t[["study", "protocol", "split", "workload"]].itertuples(index=False, name=None))
        if len(populations) != 1:
            raise TableError(f"arm {name}: rows of several studies, protocols, splits or workloads")
        population = population or populations
        if populations != population:
            raise TableError(f"arm {name} is of {populations.pop()}, {next(iter(arms))} of {next(iter(population))}")
        _duplicates(t, OBSERVATION, f"arm {name}")
        t = t.set_index(["layout", "deadline_ms", "batch"]).sort_index()
        if keys is None:
            keys, members = t.index, t.jobs
        elif not t.index.equals(keys):
            raise TableError(f"arm {name} covers other observations than {next(iter(arms))}")
        elif not t.jobs.equals(members):
            raise TableError(f"arm {name}: ordered jobs differ")
        cols[name] = t[value]
    return pd.DataFrame(cols)


def check_coverage(b: pd.DataFrame, policies: list[str], observations: pd.DataFrame) -> None:
    """Every promised policy covers exactly the promised observations (a frame of OBSERVATION columns); nothing else is present."""
    want = set(map(tuple, observations[OBSERVATION].itertuples(index=False)))
    present = set(b.policy)
    if present - set(policies):
        raise TableError(f"unexpected policies {sorted(present - set(policies))[:3]}")
    for p in policies:
        got = set(map(tuple, b.loc[b.policy == p, OBSERVATION].itertuples(index=False)))
        if got != want:
            lack, more = want - got, got - want
            raise TableError(f"policy {p}: {len(lack)} promised observations missing, {len(more)} unexpected "
                             f"(e.g. {next(iter(lack or more))})")


