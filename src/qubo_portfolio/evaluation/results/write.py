"""Writing and reading a new simulation's tables at full precision (design note 14, §1).

A results folder holds batches.csv.gz, jobs.csv.gz (floats %.17g, read back with the round-trip parser, so every float is the
same double; missing stays an empty field), an experiment's own columns in extra.csv.gz (keyed as the batches, if it has any) and manifest.json (tables.Manifest plus the sha256 of the two tables). gzip without a
time stamp, so equal tables give equal bytes. A folder is written once."""
from __future__ import annotations

import dataclasses
import gzip
import json
from pathlib import Path

import pandas as pd

from ...data import index
from ...data.tables import read_exact
from .tables import BATCH_COLUMNS, JOB_COLUMNS, Manifest, TableError, check_tables, frame

FLOAT_FORMAT = "%.17g"
FILES = {"batch": "batches.csv.gz", "job": "jobs.csv.gz"}
EXTRA = "extra.csv.gz"


def write(folder: Path, batches: pd.DataFrame, jobs: pd.DataFrame, manifest: Manifest, extra: pd.DataFrame | None = None) -> None:
    folder = Path(folder)
    check_tables(batches, jobs)
    folder.mkdir(parents=True)
    hashes = {}
    tables = {FILES["batch"]: frame(batches, "batch"), FILES["job"]: frame(jobs, "job")}
    if extra is not None:
        tables[EXTRA] = extra
    for name, t in tables.items():
        with gzip.GzipFile(folder / name, "wb", mtime=0) as f:
            f.write(t.to_csv(index=False, float_format=FLOAT_FORMAT).encode())
        hashes[name] = index.sha256(folder / name)
    (folder / "manifest.json").write_text(json.dumps({**dataclasses.asdict(manifest), "tables": hashes}, indent=1) + "\n")


def read(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame, Manifest]:
    """The tables as written; refuses a table whose bytes are not the manifest's, or tables that fail their checks."""
    folder = Path(folder)
    m = json.loads((folder / "manifest.json").read_text())
    for name, want in m.pop("tables").items():
        if index.sha256(folder / name) != want:
            raise TableError(f"{folder / name}: not the table the manifest records")
    out = []
    for kind, columns in (("batch", BATCH_COLUMNS), ("job", JOB_COLUMNS)):
        dtypes = {c: ("string" if t == "object" else t) for c, t in columns.items() if t not in ("float64",)}
        t = read_exact(folder / FILES[kind], dtype=dtypes, keep_default_na=False, na_values={c: [""] for c in columns})
        for c, typ in columns.items():
            if typ == "object":
                t[c] = t[c].astype(object).where(t[c].notna(), None)
        out.append(frame(t, kind))
    check_tables(*out)
    return out[0], out[1], Manifest(**m)


def read_extra(folder: Path) -> pd.DataFrame:
    """The experiment's own columns, one row per result."""
    return read_exact(Path(folder) / EXTRA)
