"""Reading the paper's run (report_20261216) into the batch and job tables (reproduction only).

Three sources, each labelled with its path, sha256 (checked against data/FILES.csv.gz) and precision:
- read_run       the run's full-precision tables, RUN/<split>/match/jobs.csv.gz (one call per job; arm lgbm_huber_arrival,
                 value q_deadline) and copies_jobs.csv.gz (local search, value), with copies_batches.csv (B'). Job losses are
                 computed here (loss.job_loss) from the references given (g*, g_rand of gap.py). Default: the six methods the
                 port reproduces, forest / kNN x water-filling, local search, local search without transfers.
- read_exported  the exported numbers (data/results/numbers: batches %.8g, jobs %.10g, instances %.10g), all 29 methods; job
                 losses and references as exported, never recomputed from the rounded references (DEPARTURES G2).
- read_live      a live study's readings (data/results/live_readings/<date>/<split>/batches.csv), by protocol: the 17 Dec on-clock
                 study or the 16 Dec preplanned one; the file must be the one recorded for that protocol.

Budgets from 500 ms only (the paper's). Positions are the batch manifest's (datasets/batches.json); `source_order` keeps each
job's place in its source file."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from ... import paths
from ...data import datasets, index
from ...data.tables import read_exact
from .. import export
from ..loss import batch_rows, job_loss
from .tables import JOB_COLUMNS, Manifest, TableError, check_tables, deadline_ms, devices, frame, split_name

RUN_ID = "report_20261216"
STUDY, PROTOCOL = "main", "simulated"
ARRIVAL = "lgbm_huber_arrival"
MIN_BUDGET_MS = 500
REPRODUCED = (("et_q_plain", "minmax_wf"), ("knn_euclid", "minmax_wf"), ("et_q_plain", "cp_Et"), ("knn_euclid", "cp_Et"),
              ("et_q_plain", "cp_E"), ("knn_euclid", "cp_E"))
LIVE = {"on_clock": "2026-12-17", "preplanned": "2026-12-16"}
LIVE_METHODS = {"et_q_plain x cp_Et": ("et_q_plain", "cp_Et"), "et_q_plain x minmax_wf": ("et_q_plain", "minmax_wf"),
                "knn_euclid x cp_Et": ("knn_euclid", "cp_Et")}
Tables = tuple[pd.DataFrame, pd.DataFrame, Manifest]


def recorded_hashes() -> dict[str, str]:
    """{path under data/: sha256} of the data record (data/FILES.csv.gz)."""
    return {r["path"]: r["sha256"] for r in index.read_files()}


def _source(data: Path, relative: str, hashes: Mapping[str, str] | None, seen: dict[str, str]) -> Path:
    """The file data/<relative>, refused unless its sha256 is the one recorded for that path."""
    want = (recorded_hashes() if hashes is None else hashes).get(relative)
    path = Path(data) / relative
    got = index.sha256(path)
    if want is None:
        raise TableError(f"{relative}: no recorded hash, provenance unknown")
    if got != want:
        raise TableError(f"{relative}: sha256 {got[:12]} is not the recorded {want[:12]} (another file in its place?)")
    seen[relative] = got
    return path


def positions() -> pd.DataFrame:
    """The batch manifest: split, size, batch, instance, position (order of the batch's instances)."""
    rows = [(b["split"], b["size"], b["batch"], name, p) for b in datasets.batches("batches") for p, name in enumerate(b["instances"])]
    return pd.DataFrame(rows, columns=pd.Index(["split", "size", "batch", "instance", "position"]))


def _placed(j: pd.DataFrame) -> pd.DataFrame:
    """Adds position (from the manifest) and source_order (file order within the batch); refuses a job not in its batch."""
    j = j.copy()
    j["size"] = j.layout.map(devices)
    j["source_order"] = j.groupby(["split", "run_key", "layout", "deadline_ms", "batch"], sort=False).cumcount()
    m = j.merge(positions(), on=["split", "size", "batch", "instance"], how="left", validate="many_to_one")
    if m.position.isna().any():
        r = m[m.position.isna()].iloc[0]
        raise TableError(f"job {r.instance} is not in batch {r.split} size {r.size} {r.batch} of the manifest")
    n = m.groupby(["split", "run_key", "layout", "deadline_ms", "batch"], sort=False).instance.transform("size")
    if (n != m["size"]).any():
        raise TableError("a batch has another number of jobs than its manifest")
    return m.drop(columns=["size", "run_key"])


POOLS = {"mqlib": "mqlib", "native": "generated", "generated": "generated"}


def families(data: Path = paths.DATA) -> dict[str, str]:
    """{instance: the family as the paper labelled it}."""
    return read_exact(paths.within(data, paths.BUILD_INSTANCES)).drop_duplicates("instance").set_index("instance").family.to_dict()


def _labels(j: pd.DataFrame, data: Path, hashes: Mapping[str, str] | None, seen: dict[str, str]) -> pd.DataFrame:
    """pool from the master list; family as the paper labelled it, from the performance build's instance table (the exporter's
    source: generated families carry the prefix `native:`)."""
    master = datasets.instances()
    rel = str(paths.BUILD_INSTANCES.relative_to(paths.DATA))
    fam = read_exact(_source(data, rel, hashes, seen)).drop_duplicates("instance").set_index("instance").family
    j["pool"] = j.instance.map(lambda n: master[n]["pool"])
    j["family"] = j.instance.map(fam)
    if j.family.isna().any():
        raise TableError(f"{rel}: no family for {j.instance[j.family.isna()].iloc[0]}")
    return j


def _common(t: pd.DataFrame, split: str, run: str = RUN_ID, study: str = STUDY, protocol: str = PROTOCOL) -> pd.DataFrame:
    t = t.loc[t.budget_ms >= MIN_BUDGET_MS].copy()
    t["study"], t["protocol"], t["split"], t["run"], t["workload"] = study, protocol, split, run, 1
    t["deadline_ms"] = t.budget_ms.astype(np.int64)
    t["run_policy"] = t.policy
    t["policy"] = [export.run_policy(m, p).id for m, p in zip(t.model, t.policy)]
    t["run_key"] = t.policy
    return t


def read_run(split: str, references: Mapping[str, tuple[float, float]], pairs: tuple[tuple[str, str], ...] = REPRODUCED,
             data: Path = paths.DATA, hashes: Mapping[str, str] | None = None) -> Tables:
    """The run's own tables of one split for the given (model, policy) pairs; references {instance: (g*, g_rand)}."""
    split = split_name(split)
    folder = f"{paths.RUN.relative_to(paths.DATA)}/{split}/match"
    seen: dict[str, str] = {}
    one = [p for p in pairs if p[1] not in ("cp_Et", "cp_E")]
    many = [p for p in pairs if p[1] in ("cp_Et", "cp_E")]
    parts = []
    if one:
        j = read_exact(_source(data, f"{folder}/jobs.csv.gz", hashes, seen),
                       usecols=["arm", "model", "policy", "layout", "budget_ms", "batch", "instance", "q_deadline", "N_plan",
                                "N_launch", "T_real", "start_ms"])
        j = j.loc[(j.arm == ARRIVAL) & pd.Series(list(zip(j.model, j.policy)), index=j.index).isin(one)]
        j = _common(j, split)
        j["value"], j["planned_calls"] = j.q_deadline, 1
        j["launched_calls"], j["read_calls"] = (j.N_launch >= 0).astype(int), (j.T_real >= 0).astype(int)
        j["resized"] = ((j.N_launch >= 0) & (j.N_launch != j.N_plan)).astype(int)
        j["planning_ms"] = j.budget_ms - j.start_ms
        j["source"] = f"{folder}/jobs.csv.gz"
        parts.append(j)
    if many:
        c = read_exact(_source(data, f"{folder}/copies_jobs.csv.gz", hashes, seen),
                       usecols=["model", "policy", "layout", "budget_ms", "batch", "instance", "n_calls", "value", "regret", "real"])
        c = _common(c.loc[pd.Series(list(zip(c.model, c.policy)), index=c.index).isin(many)], split)
        real = [json.loads(r) for r in c.real]
        if any(len(r) != n for r, n in zip(real, c.n_calls)):
            raise TableError("copies_jobs: n_calls differs from the calls listed")
        c["planned_calls"] = c.n_calls
        c["read_calls"] = [sum(1 for x in r if x[2] >= 0) for r in real]
        cb = read_exact(_source(data, f"{folder}/copies_batches.csv", hashes, seen),
                        usecols=["arm", "model", "policy", "layout", "budget_ms", "batch", "plan_budget_ms"])
        cb = cb.loc[cb.arm == ARRIVAL].drop(columns="arm").rename(columns={"policy": "run_policy"})
        c = c.merge(cb, on=["model", "run_policy", "layout", "budget_ms", "batch"], how="left", validate="many_to_one")
        if c.plan_budget_ms.isna().any():
            raise TableError("a local-search batch without its B' in copies_batches.csv")
        c["planning_ms"] = c.plan_budget_ms
        c["source"] = f"{folder}/copies_jobs.csv.gz"
        parts.append(c)
    j = _labels(_placed(pd.concat(parts, ignore_index=True)), data, hashes, seen)
    missing = sorted(set(j.instance) - set(references))
    if missing:
        raise TableError(f"no reference for {len(missing)} instances, e.g. {missing[:3]}")
    j["best"] = j.instance.map(lambda n: references[n][0])
    j["random"] = j.instance.map(lambda n: references[n][1])
    j["loss"] = job_loss(j.value, j.best, j.random)
    j["fallback"] = j.read_calls == 0
    j["precision"] = 0
    planning = j.groupby(["policy", "layout", "deadline_ms", "batch"]).planning_ms.agg(["min", "max"])
    if (planning["min"] != planning["max"]).any():
        raise TableError("B' differs between the jobs of a batch")
    jobs = frame(j.loc[:, [c for c in j.columns if c in JOB_COLUMNS]], "job")
    b = batch_rows(jobs).merge(planning["min"].rename("planning_ms").reset_index(), on=["policy", "layout", "deadline_ms", "batch"],
                               validate="one_to_one")
    b["source"] = b.policy.map(dict(zip(j.policy, j.source)))
    b["precision"] = 0
    batches = frame(b.drop(columns="worst_instance"), "batch")
    check_tables(batches, jobs)
    manifest = Manifest(RUN_ID, STUDY, PROTOCOL, seen, {s: 0 for s in seen}, ["position (datasets/batches.json)", "loss", "family", "pool"],
                        sorted(set(batches.policy)), int(batches[["layout", "deadline_ms", "batch"]].drop_duplicates().shape[0]), {},
                        f"{split}; references from gap.py; one-call jobs: launched / read / resized from N_launch, T_real, N_plan")
    return batches, jobs, manifest


def read_exported(data: Path = paths.DATA, hashes: Mapping[str, str] | None = None, splits: tuple[str, ...] = ("validation", "test"),
                  methods: tuple[str, ...] | None = None) -> Tables:
    """The exported numbers of all 29 methods (or `methods`), both splits: batch losses at 8, job losses, values and references at
    10 significant digits, as written."""
    folder = str(paths.NUMBERS.relative_to(paths.DATA))
    seen: dict[str, str] = {}
    b = read_exact(_source(data, f"{folder}/batches.csv.gz", hashes, seen))
    j = read_exact(_source(data, f"{folder}/jobs.csv.gz", hashes, seen))
    inst = read_exact(_source(data, f"{folder}/instances.csv", hashes, seen)).set_index("instance")
    out = []
    for t in (b, j):
        t["split"] = t.split.map(split_name)
        t = t.loc[t.split.isin(splits) & (t.method.isin(methods) if methods else True)].copy()
        unknown = set(t.method) - set(export.METHODS)
        if unknown:
            raise TableError(f"unknown export methods {sorted(unknown)}")
        t["policy"] = t.method.map(lambda m: export.METHODS[m].id)
        t["deadline_ms"] = deadline_ms(t.deadline_s)
        t["study"], t["protocol"], t["run"], t["workload"], t["run_key"] = STUDY, PROTOCOL, RUN_ID, 1, t.policy
        out.append(t)
    b, j = out
    j = j.rename(columns={"gap": "value"})
    j = _placed(j)
    j["pool"], j["family"] = j.instance.map(inst.pool).map(POOLS), j.instance.map(inst.family)
    j["best"], j["random"] = j.instance.map(inst.gap_best), j.instance.map(inst.gap_random)
    j["source"], j["precision"] = f"{folder}/jobs.csv.gz", export.PRECISION["jobs"]
    jobs = frame(j.drop(columns=["method", "deadline_s"]), "job")
    derived = batch_rows(jobs)
    b = b.drop(columns=["method", "deadline_s", "run_key"]).merge(
        derived.drop(columns=["loss", "worst_instance"]), on=["study", "protocol", "split", "workload", "layout", "deadline_ms", "batch",
                                                               "run", "policy"], how="left", validate="one_to_one")
    if b.jobs.isna().any():
        raise TableError("an exported batch has no job rows")
    b["source"], b["precision"] = f"{folder}/batches.csv.gz", export.PRECISION["batches"]
    batches = frame(b, "batch")
    check_tables(batches, jobs)
    manifest = Manifest(RUN_ID, STUDY, PROTOCOL, seen, {s: export.PRECISION[Path(s).name.split(".")[0]] for s in seen},
                        ["position (datasets/batches.json)", "worst_position", "worst_family"], sorted(set(batches.policy)),
                        int(batches[["split", "layout", "deadline_ms", "batch"]].drop_duplicates().shape[0]), {},
                        "the paper's exported numbers (export_numbers.py); losses not recomputed")
    return batches, jobs, manifest


def read_live(split: str, protocol: str = "on_clock", data: Path = paths.DATA, hashes: Mapping[str, str] | None = None) -> Tables:
    """Batch and job rows of a live study: run live_<date> (the live losses) and live_<date>_simulated (the simulation of the same
    plan). The study's jobs are its own batches (not the evaluation's); positions are their order in the readings' jobs file."""
    if protocol not in LIVE:
        raise TableError(f"unknown live protocol {protocol!r}; known {sorted(LIVE)}")
    split, date = split_name(split), LIVE[protocol]
    folder = f"{paths.LIVE_READINGS.relative_to(paths.DATA)}/{date}/{split}"
    seen: dict[str, str] = {}
    j = read_exact(_source(data, f"{folder}/jobs.csv.gz", hashes, seen))
    _source(data, f"{folder}/batches.csv", hashes, seen)
    if protocol == "on_clock" and set(j.method) != {"et_q_plain x cp_Et"}:
        raise TableError(f"{folder}: the on-clock study ran the chosen policy only")
    j["policy"] = [export.run_policy(*LIVE_METHODS[m]).id if m in LIVE_METHODS else export.METHODS["static_portfolio"].id for m in j.method]
    j["batch"] = j.batch.str.split("|").str[-1].astype(np.int64)
    j["deadline_ms"] = j.budget_ms.astype(np.int64)
    j["position"] = j.groupby(["policy", "layout", "deadline_ms", "batch"], sort=False).cumcount()
    j["source_order"] = j.position
    j = _labels(j, data, hashes, seen)
    parts = []
    for run, column in ((f"live_{date}", "live"), (f"live_{date}_simulated", "sim")):
        x = j.assign(run=run, value=j[column], loss=j[f"loss_{column}"], study="live", protocol=protocol, split=split,
                     source=f"{folder}/jobs.csv.gz", precision=0)
        x["workload"] = [n // devices(lay) for n, lay in zip(x.groupby(["policy", "layout", "deadline_ms", "batch"]).instance.transform("size"), x.layout)]
        parts.append(x)
    j = pd.concat(parts, ignore_index=True)
    jobs = frame(j.loc[:, [c for c in j.columns if c in JOB_COLUMNS]], "job")
    b = batch_rows(jobs)
    b["source"], b["precision"] = f"{folder}/batches.csv", 0
    batches = frame(b.drop(columns="worst_instance"), "batch")
    check_tables(batches, jobs)
    stored = read_exact(Path(data) / folder / "batches.csv")
    stored["batch"] = stored.batch.str.split("|").str[-1].astype(np.int64)
    for run, column in ((f"live_{date}", "loss_live"), (f"live_{date}_simulated", "loss_sim")):
        mine = batches[batches.run == run].set_index(["layout", "deadline_ms", "batch"]).loss
        theirs = stored.set_index([stored.layout, stored.budget_ms.astype(np.int64), stored.batch])[column]
        if stored.method.nunique() == 1 and not (mine.sort_index().to_numpy() == theirs.sort_index().to_numpy()).all():
            raise TableError(f"{folder}: batch losses are not the largest job losses of the readings")
    manifest = Manifest(f"live_{date}", "live", protocol, seen, {s: 0 for s in seen}, ["position (file order)"],
                        sorted(set(batches.policy)), int(batches[["layout", "deadline_ms", "batch"]].drop_duplicates().shape[0]), {},
                        f"live readings of {date}")
    return batches, jobs, manifest
