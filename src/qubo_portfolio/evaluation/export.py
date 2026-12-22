"""The paper's 29 method names and the run's (model, policy) names <-> our policy identities, and the export of batch and job
tables at the paper's precisions (parent scheduling_paper/v2/tools/export_numbers.py).

The exporter wrote, per split (`valid` / `test`) and budgets from 500 ms: batches.csv.gz (split, method, layout, deadline_s,
batch, loss) with %.8g; jobs.csv.gz (... instance, loss, gap) with %.10g; summary.csv (mean = mean of the layouts' means, median
and 90th percentile over the pooled batches, all of the UNCLIPPED losses; batches) with %.6g; calls.csv.gz with %.6g."""
from __future__ import annotations

import gzip
from pathlib import Path

import pandas as pd

from .results.tables import Policy, TableError

PRECISION = {"batches": 8, "jobs": 10, "summary": 6, "calls": 6, "instances": 10}
SPLIT_TAG = {"validation": "valid", "test": "test"}
PREDICTORS = {"forest": "et_q_plain", "knn": "knn_euclid", "training_mean": "best_single"}
ONE_CALL = {"water_filling": "minmax_wf", "greedy": "greedy", "independent_by_size": "indep_size",
            "pairs_first_quality": "af_quality"}
STARTS = {"copies": ("water_filling", "yes", ""), "copies_no_transfer": ("water_filling", "no", ""),
          "copies_from_empty": ("empty", "yes", ""), "copies_from_greedy": ("greedy", "yes", ""),
          "copies_first_pass": ("empty", "yes", "first_pass")}
ALGORITHMS = ("SA", "bSB", "dSB", "tabu")
MAIN_TABLE = ("static_portfolio", "pairs_first_modos+forest", "copies+training_mean", "water_filling+forest",
              "copies_from_empty+forest", "copies+forest")


def _methods() -> dict[str, Policy]:
    out: dict[str, Policy] = {"static_portfolio": Policy("static")}
    for p in PREDICTORS:
        for planner in ONE_CALL:
            out[f"{planner}+{p}"] = Policy(planner, p)
    for p in ("forest", "knn"):
        out[f"pairs_first_modos+{p}"] = Policy("pairs_first_modos", p, variant="within:share")
        for name, (start, transfers, search) in STARTS.items():
            out[f"{name}+{p}"] = Policy("local_search", p, start, transfers, search)
    out["copies+training_mean"] = Policy("local_search", "training_mean", "water_filling", "yes")
    for a in ALGORITHMS:
        out[f"queue+{a}"] = Policy("queue", variant=a)
    out.pop("pairs_first_quality+training_mean")
    return out


METHODS = _methods()
assert len(METHODS) == 29
METHOD_OF = {p.id: m for m, p in METHODS.items()}
ALIASES = {"S": METHODS["static_portfolio"], "G": METHODS["greedy+forest"], "W": METHODS["water_filling+forest"],
           "L": METHODS["copies+forest"], "E": METHODS["copies_from_empty+forest"]}


def run_policy(model: str, policy: str) -> Policy:
    """Our identity of a (model, policy) pair of the run's files (match/jobs.csv.gz, copies_jobs.csv.gz)."""
    if policy == "queue" and model.startswith("single_"):
        return METHODS[f"queue+{model[7:]}"]
    pred = {v: k for k, v in PREDICTORS.items()}.get(model)
    one = {v: k for k, v in ONE_CALL.items()}.get(policy)
    if pred and one:
        return Policy(one, pred)
    if pred and policy in ("cp_Et", "cp_E"):
        return Policy("local_search", pred, "water_filling", "yes" if policy == "cp_Et" else "no")
    raise TableError(f"no policy identity for the run's {model} x {policy}")


def method(policy: str) -> str:
    """The run's export name of a policy id."""
    if policy not in METHOD_OF:
        raise TableError(f"policy {policy!r} has no name in the paper's export")
    return METHOD_OF[policy]


def _keys(t: pd.DataFrame) -> pd.DataFrame:
    if (t.workload != 1).any() or t[["study", "protocol"]].drop_duplicates().shape[0] != 1:
        raise TableError("the export holds one study and protocol at one job per device")
    return pd.DataFrame({"split": t.split.map(SPLIT_TAG), "method": t.policy.map(method), "layout": t.layout,
                         "deadline_s": t.deadline_ms / 1000, "batch": t.batch})


def batches(b: pd.DataFrame) -> pd.DataFrame:
    """batches.csv.gz rows, in its order."""
    out = _keys(b).assign(loss=b.loss.to_numpy())
    return out.sort_values(["split", "method", "layout", "deadline_s", "batch"], kind="stable").reset_index(drop=True)


def jobs(j: pd.DataFrame) -> pd.DataFrame:
    """jobs.csv.gz rows (gap = the job's value), by batch and within a batch in the source's order (the position in the batch where a
    row has none): of two jobs with equal losses the paper's bootstrap took the first in this order."""
    order = j.source_order.fillna(j.position).to_numpy("int64")
    out = _keys(j).assign(instance=j.instance.to_numpy(), loss=j.loss.to_numpy(), gap=j.value.to_numpy(), _p=order)
    return out.sort_values(["split", "method", "layout", "deadline_s", "batch", "_p"], kind="stable").drop(columns="_p").reset_index(drop=True)


def summary(b: pd.DataFrame) -> pd.DataFrame:
    """summary.csv rows: per split, method and deadline the mean of the layouts' means, the pooled median and 90th percentile of
    the batch losses, and the number of batches."""
    x = batches(b)
    g = x.groupby(["split", "method", "deadline_s"])
    s = pd.DataFrame({"mean": x.groupby(["split", "method", "deadline_s", "layout"]).loss.mean().groupby(["split", "method", "deadline_s"]).mean(),
                      "median": g.loss.median(), "p90": g.loss.quantile(.9), "batches": g.size()}).reset_index()
    s.insert(2, "main_table", s.method.isin(MAIN_TABLE))
    return s


def calls(c: pd.DataFrame, split: str) -> pd.DataFrame:
    """calls.csv.gz rows of one split (results.methods.read_calls), in the order given."""
    out = c.drop(columns="deadline_ms")
    out.insert(0, "split", SPLIT_TAG[split])
    out.insert(3, "deadline_s", c.deadline_ms / 1000)
    return out


def text(rows: pd.DataFrame, kind: str) -> str:
    """The CSV text the exporter wrote for these rows (pandas, float_format at the kind's precision)."""
    return rows.to_csv(index=False, float_format=f"%.{PRECISION[kind]}g")


def write(folder: Path, b: pd.DataFrame, j: pd.DataFrame) -> None:
    """batches.csv.gz, jobs.csv.gz, summary.csv in the exporter's format (gzip without a time stamp); refuses an existing folder."""
    folder = Path(folder)
    folder.mkdir(parents=True)
    for name, rows, kind in (("batches.csv.gz", batches(b), "batches"), ("jobs.csv.gz", jobs(j), "jobs")):
        with gzip.GzipFile(folder / name, "wb", mtime=0) as f:
            f.write(text(rows, kind).encode())
    (folder / "summary.csv").write_text(text(summary(b), "summary"))
