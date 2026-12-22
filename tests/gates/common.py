"""Shared reading of the paper's stored run for the gates (data/results/run, report_20261216): batches, the stored files, and the
truth (stored profiles and measured timing) the simulation reads. Gate code: it reads the run's own files directly.

The planners' inputs are made by this repository's prediction (Part 3): predicted timing (prediction.timing.run_predict), margins
(prediction.timing.load_margins), B' (prediction.decision_time), and the predictions of the forest and the kNN (prediction.performance); gates 1-5 of Part 3 show them
equal to the run's."""
import csv
import gzip
import json
import os
from functools import partial
from typing import Any

from qubo_portfolio import paths
from qubo_portfolio.data.tables import read_exact
from qubo_portfolio.evaluation.experiment import inputs

REPO, DATA, RUN = paths.REPO, paths.DATA, paths.RUN
SPLITS = inputs.SPLITS
ARRIVAL = "lgbm_huber_arrival"
WORKERS = int(os.environ.get("GATE_WORKERS", 6))


def read_csv(path, **kw) -> Any:
    """`read_exact`; typed Any, since the type checker cannot know the columns of a table's rows."""
    return read_exact(path, **kw)


def protocol():
    return json.loads((RUN / "protocol.json").read_text())


Run = inputs.StoredRun
Truth = partial(inputs.Truth, workers=WORKERS)
predictions = partial(inputs.predictions, workers=WORKERS)
WEIGHTING = inputs.WEIGHTING


def references(run):
    """{instance: (g*, g_rand)} of the reported loss; `run` needs only `names` and `pool` ({instance: pool})."""
    return inputs.references({n: run.pool[n] for n in run.names}, WORKERS)


def exported_losses(split_tag):
    """{(method, layout, deadline_s string, batch): loss string} of data/results/numbers/batches.csv.gz (written with %.8g)."""
    out = {}
    with gzip.open(paths.EXPORTED_BATCHES, "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] == split_tag:
                out[(r["method"], r["layout"], r["deadline_s"], int(r["batch"]))] = r["loss"]
    return out


def deadline_s(B):
    return f"{B / 1000:g}"


def as_exported(x):
    """A loss as numbers/batches.csv.gz writes it (pandas float_format %.8g)."""
    return "%.8g" % x
