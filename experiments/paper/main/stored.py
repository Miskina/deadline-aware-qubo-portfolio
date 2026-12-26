"""The paper's stored results of the 29 methods (made with its original code) in the common tables; nothing is planned. `paper_check`
compares the new results with them.

    python -m experiments.paper.main.stored results/stored/main/validation

calls    every call of the one-call methods (as launched and read), of the local searches with and without transfers, the training mean's and
         the static portfolio's (as planned). Not stored: Modos et al.'s and the local searches' from other starts
extra    the predicted value and the numbers of moves of the local searches (from other starts: moves and transfers together, as `steps`)"""
import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

from experiments.paper.main import setup
from qubo_portfolio import paths
from qubo_portfolio.data import datasets
from qubo_portfolio.data.tables import read_exact
from qubo_portfolio.evaluation.experiment import inputs
from qubo_portfolio.evaluation.experiment.provenance import Reads
from qubo_portfolio.evaluation.export import METHODS, PREDICTORS, run_policy
from qubo_portfolio.evaluation.results import methods, write
from qubo_portfolio.evaluation.results.run import ARRIVAL, MIN_BUDGET_MS, PROTOCOL, RUN_ID
from qubo_portfolio.evaluation.results.tables import JOB, RESULT, TableError, frame
from qubo_portfolio.evaluation.results.validation import check_observations

NAME = {own: p for p, own in PREDICTORS.items()}
KEY = ["policy", "layout", "deadline_ms", "batch"]


def _with_policy(t: pd.DataFrame, policies: Iterable[str]) -> pd.DataFrame:
    t = t.assign(policy=list(policies), deadline_ms=t.budget_ms.astype("int64"))
    return t.loc[t.deadline_ms >= MIN_BUDGET_MS]


def one_call(folder: Path) -> pd.DataFrame:
    """The calls of the methods with one call per job, from the run's job table."""
    j = read_exact(folder / "match/jobs.csv.gz", usecols=["arm", "model", "policy", "layout", "budget_ms", "batch", "instance", "slot", "configuration",
                                                          "N_plan", "N_launch", "T_real", "L"])
    j = j.loc[(j.arm == ARRIVAL) & pd.Series([pair in methods.IN_RUN for pair in zip(j.model, j.policy)], j.index)]
    j = _with_policy(j, (run_policy(m, p).id for m, p in zip(j.model, j.policy))).rename(columns={"slot": "device", "N_plan": "planned", "N_launch": "launched", "T_real": "read"})
    return j.assign(profile_end=j.L - 1)


def _calls(t: pd.DataFrame) -> pd.DataFrame:
    """One row per call of each row's list [[device, configuration, planned count, planned ms], ...]."""
    calls = t.calls.map(json.loads).explode().dropna()
    listed = pd.DataFrame(calls.tolist(), index=calls.index, columns=pd.Index(["device", "configuration", "planned", "planned_ms"]))
    return t[[*KEY, "instance"]].join(listed.drop(columns="planned_ms"), how="inner")


def several_calls(split: str) -> pd.DataFrame:
    """The calls of the local searches of the run, of the training mean under it and of the static portfolio."""
    run = read_exact(paths.RUN / split / "match/copies_calls.csv.gz")
    fixed = read_exact(paths.BASELINES / split / "calls.csv.gz")
    return pd.concat([_calls(_with_policy(run, (run_policy(m, p).id for m, p in zip(run.model, run.policy)))),
                      _calls(_with_policy(fixed, (METHODS[methods.FIXED[p]].id for p in fixed.policy)))])


def searches(split: str) -> pd.DataFrame:
    """The local searches' predicted values and moves."""
    run = read_exact(paths.RUN / split / "match/copies_batches.csv")
    run = run.loc[(run.arm == ARRIVAL) & run.policy.isin(["cp_Et", "cp_E"])]
    run = _with_policy(run, (run_policy(m, p).id for m, p in zip(run.model, run.policy))).rename(columns={"max_rel_plan": "predicted"})
    start = read_exact(paths.START_TEST / split / "plans.csv.gz")
    start = start.loc[start.start != "wf"]
    start = _with_policy(start, (METHODS[f"{methods.STARTS[s]}+{NAME[m]}"].id for s, m in zip(start.start, start.model)))
    start = start.rename(columns={"emax": "predicted", "moves": "steps"})
    return pd.concat([run[[*KEY, "predicted", "moves", "transfers"]].assign(steps=run.moves + run.transfers), start[[*KEY, "predicted", "steps"]]])


def planned_calls(split: str, calls: pd.DataFrame, jobs: pd.DataFrame) -> pd.Series:
    """Per job row the number of planned calls: the run's where it has one, counted where the calls are stored, and the stored numbers of
    the searches from other starts; missing for Modos et al."""
    start = read_exact(paths.START_TEST / split / "jobs.csv.gz")
    start = start.loc[start.start != "wf"]
    start = _with_policy(start, (METHODS[f"{methods.STARTS[s]}+{NAME[m]}"].id for s, m in zip(start.start, start.model)))
    of_start = start.set_index([*KEY, "instance"]).calls
    at = pd.MultiIndex.from_frame(jobs[[*KEY, "instance"]])
    counted = calls.groupby([*KEY, "instance"]).size().reindex(at, fill_value=0).where(jobs.policy.isin(calls.policy.unique()).to_numpy())
    return jobs.planned_calls.fillna(pd.Series(counted.fillna(of_start.reindex(at)).to_numpy(), jobs.index).astype("Int64"))


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("out", type=Path)
    a.add_argument("--workers", type=int, default=4)
    args = a.parse_args()
    out = args.out.resolve()
    reads, split = Reads(setup.HERE), out.name
    pools = {n: datasets.instances()[n]["pool"] for n in (paths.RUN / split / "instances.txt").read_text().split()}
    b, j, manifest = methods.read_methods(split, inputs.references(pools, args.workers))
    check_observations(b, setup.all_batches(split), [p.id for p in METHODS.values()], "the stored comparison")
    key: dict[str, Any] = dict(study=setup.STUDY, protocol=PROTOCOL, split=split, workload=1, run=RUN_ID)
    calls = pd.concat([one_call(paths.RUN / split), several_calls(split)]).assign(**key)
    j["planned_calls"] = planned_calls(split, calls, j)
    b = b.drop(columns="calls").merge(j.groupby(RESULT).planned_calls.sum(min_count=1).rename("calls").reset_index(), on=RESULT, validate="one_to_one")
    calls = calls.merge(j[[*JOB, "instance"]], on=[*RESULT, "instance"], how="left", validate="many_to_one")
    if bool(calls.position.isna().any()):
        raise TableError("a stored call of a job that is not in the job table")
    extra = searches(split).assign(**key)
    made = reads.record()
    manifest.made, manifest.notes = made, "the results stored with the paper; the losses computed here"
    write.write(out, b, j, manifest, extra[[*RESULT, "predicted", "moves", "transfers", "steps"]].reset_index(drop=True),
                frame(calls[[c for c in calls if c in [*JOB, "instance", "device", "configuration", "planned", "launched", "read", "profile_end"]]], "call"))


if __name__ == "__main__":
    main()
