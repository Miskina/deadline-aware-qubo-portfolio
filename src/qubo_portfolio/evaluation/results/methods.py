"""All 29 methods of the paper's comparison at full precision, as one pair of tables (design note 23; reproduction only).

Fourteen one-call rows and the local searches with and without transfers are in the run's own tables (run.read_run); the other
nine are in the evidence studies next to it: the static portfolio and the training mean under local search (baselines), Módos
adapted (modos), the local search from other starts (start). Each study holds one value per job; the losses are computed here."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from ... import paths
from ...data.tables import read_exact
from .. import export
from ..loss import batch_rows, job_loss
from . import run as run_tables
from .tables import JOB_COLUMNS, Manifest, TableError, check_tables, frame, split_name

STARTS = {"empty": "copies_from_empty", "greedy": "copies_from_greedy", "first_pass": "copies_first_pass"}
FIXED = {"static": "static_portfolio", "mean_copies": "copies+training_mean"}
PREDICTOR = {v: k for k, v in export.PREDICTORS.items()}
IN_RUN = (*((m, p) for p in export.ONE_CALL.values() for m in export.PREDICTORS.values() if (m, p) != ("best_single", "af_quality")),
          *((m, p) for p in ("cp_Et", "cp_E") for m in ("et_q_plain", "knn_euclid")),
          *((f"single_{a}", "queue") for a in export.ALGORITHMS))


def _studies(split: str, data: Path, hashes: Mapping[str, str], seen: dict[str, str]) -> pd.DataFrame:
    """The nine methods outside the run's tables: method, layout, budget_ms, batch, instance, value, source."""
    def read(folder: Path) -> pd.DataFrame:
        rel = f"{folder.relative_to(paths.DATA)}/{split}/jobs.csv.gz"
        return read_exact(run_tables._source(data, rel, hashes, seen)).assign(source=rel)
    fixed, modos, start = read(paths.BASELINES), read(paths.MODOS), read(paths.START_TEST)
    modos, start = modos.loc[modos.variant == "within:share"], start.loc[start.start != "wf"]
    rows = pd.concat([fixed.assign(method=fixed.policy.map(FIXED)),
                      modos.assign(method="pairs_first_modos+" + modos.model.map(PREDICTOR)),
                      start.assign(method=start.start.map(STARTS) + "+" + start.model.map(PREDICTOR))],
                     ignore_index=True)
    return rows.loc[:, ["method", "layout", "budget_ms", "batch", "instance", "value", "source"]]


def read_methods(split: str, references: Mapping[str, tuple[float, float]], data: Path = paths.DATA,
                 hashes: Mapping[str, str] | None = None) -> run_tables.Tables:
    """Batch rows, job rows and manifest of the 29 methods on one split; refuses methods that do not cover the same batches."""
    split = split_name(split)
    hashes = run_tables.recorded_hashes() if hashes is None else hashes
    b, j, manifest = run_tables.read_run(split, references, IN_RUN, data, hashes)
    seen = manifest.sources
    x = _studies(split, data, hashes, seen)
    if x.method.isna().any():
        raise TableError("a study row without a method name")
    x = x.loc[x.budget_ms >= run_tables.MIN_BUDGET_MS].assign(
        study=run_tables.STUDY, protocol=run_tables.PROTOCOL, split=split, run=run_tables.RUN_ID, workload=1, precision=0)
    x["deadline_ms"], x["policy"] = x.budget_ms.astype("int64"), x.method.map(lambda m: export.METHODS[m].id)
    x["run_key"] = x.policy
    x = run_tables._labels(run_tables._placed(x), data, hashes, seen)
    x["best"], x["random"] = (x.instance.map(lambda n: references[n][k]) for k in (0, 1))
    x["loss"] = job_loss(x.value, x.best, x.random)
    more = frame(x.loc[:, [c for c in x.columns if c in JOB_COLUMNS]], "job")
    rows = batch_rows(more)
    rows["source"], rows["precision"] = rows.policy.map(dict(zip(x.policy, x.source))), 0
    jobs = pd.concat([j, more], ignore_index=True)
    batches = pd.concat([b, frame(rows.drop(columns="worst_instance"), "batch")], ignore_index=True)
    check_tables(batches, jobs)
    sizes = batches.groupby("policy").size()
    if set(sizes.index) != {p.id for p in export.METHODS.values()} or sizes.nunique() != 1 or sizes.iloc[0] != manifest.observations:
        raise TableError(f"the methods do not cover the same batches: {sizes.to_dict()}")
    manifest.policies, manifest.precision = sorted(sizes.index), {s: 0 for s in seen}
    return batches, jobs, manifest


def read_calls(split: str, data: Path = paths.DATA, hashes: Mapping[str, str] | None = None) -> pd.DataFrame:
    """The planned calls of the three methods the export lists, one row per call, in the order of their files:
    method, layout, deadline_ms, batch, instance, device, configuration, N, planned_ms (with margins)."""
    split = split_name(split)
    hashes = run_tables.recorded_hashes() if hashes is None else hashes
    seen: dict[str, str] = {}
    k = read_exact(run_tables._source(data, f"{paths.RUN.relative_to(paths.DATA)}/{split}/match/copies_calls.csv.gz", hashes, seen))
    s = read_exact(run_tables._source(data, f"{paths.BASELINES.relative_to(paths.DATA)}/{split}/calls.csv.gz", hashes, seen))
    k = pd.concat([k.loc[(k.model == "et_q_plain") & (k.policy == "cp_Et")].assign(method="copies+forest"),
                   s.assign(method=s.policy.map(FIXED))], ignore_index=True)
    rows = [(m, lay, int(B), int(b), i, *call) for m, lay, B, b, i, calls in zip(k.method, k.layout, k.budget_ms, k.batch, k.instance, k.calls)
            for call in json.loads(calls)]
    return pd.DataFrame(rows, columns=pd.Index(["method", "layout", "deadline_ms", "batch", "instance", "device", "configuration", "N", "planned_ms"]))
