"""Gate C: the local search reproduces the run's plans exactly.

    .venv/bin/python tests/gates/gate_c_local_search.py [--split validation|test] [--limit K] [--policy cp_Et|cp_E]

Predictions: the TEMPORARY adapter migration/stored_prediction.py (the parent's code on the run's planner inputs) until Part 3.
For et_q_plain and knn_euclid, every (layout, deadline, batch) of the split, LocalSearch(transfer=True) for cp_Et and
LocalSearch(transfer=False) for cp_E (while the run's files hold it), at the policy's B', against:
  match/copies_calls.csv.gz    per job its calls (device, configuration, N, planned ms) in the order the search took them
  match/copies_jobs.csv.gz     per job its expected regret (pred)
  match/copies_batches.csv     B' (plan_budget_ms), V-hat (max_rel_plan), the mean expected regret (mean_plan), moves, transfers
Exact, no tolerance.
"""
import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "migration")]
import common  # noqa: E402
import stored_prediction  # noqa: E402

from qubo_portfolio.scheduling.local_search import LocalSearch  # noqa: E402

MODELS = ("et_q_plain", "knn_euclid")
TRANSFER = {"cp_Et": True, "cp_E": False}
_W = {}


def task(args):
    model, policy, layout = args
    run, pred, C, J, Bt = (_W[k] for k in ("run", "pred", "calls", "jobs", "batches"))
    planner = LocalSearch(transfer=TRANSFER[policy])
    n, bad, first = Counter(), Counter(), {}

    def check(what, ok, where):
        n[what] += 1
        if not ok:
            bad[what] += 1
            first.setdefault(what, where)
    for (m, p, l, B, b), r in sorted(Bt.items()):
        if (m, p, l) != (model, policy, layout) or (_W["limit"] and b >= _W["limit"]):
            continue
        where = f"{run.split} {model} {policy} {layout} {B} batch {b}"
        Bp = run.planning_ms(B, model, policy, layout, b)
        check("B'", Bp == r["plan_budget_ms"], where)
        batch = run.batch(layout, B, b, Bp)
        plan, _, info = planner.plan(batch, pred[model])
        order = info.counts["order"]
        for j, job in enumerate(batch.jobs):
            mine = [[c.device, c.configuration, c.N, batch.planned_ms(j, c)] for c in order[job]]
            stored = C[(model, policy, layout, B, b, job)]
            check("calls of a job (in the order taken)", mine == stored, where + f" {job}: {mine} vs {stored}")
            check("calls of a job (as a multiset)", sorted(map(tuple, mine)) == sorted(map(tuple, stored)), where + f" {job}")
            check("expected regret of a job", info.job_values[job] == J[(model, policy, layout, B, b, job)], where + f" {job}: "
                  f"{info.job_values[job]!r} vs {J[(model, policy, layout, B, b, job)]!r}")
        check("V-hat of the plan", info.value == r["max_rel_plan"], where + f": {info.value!r} vs {r['max_rel_plan']!r}")
        check("mean expected regret", float(np.nanmean([info.job_values[x] for x in batch.jobs])) == r["mean_plan"], where)
        check("moves, transfers", (info.counts["moves"], info.counts["transfers"]) == (r["moves"], r["transfers"]),
              where + f": {(info.counts['moves'], info.counts['transfers'])} vs {(r['moves'], r['transfers'])}")
    return n, bad, first


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--split", choices=list(common.SPLITS), action="append")
    a.add_argument("--policy", choices=list(TRANSFER), action="append")
    a.add_argument("--limit", type=int, default=0, help="only batches below K (smoke)")
    args = a.parse_args()
    failed = False
    for split in args.split or list(common.SPLITS):
        t0 = time.perf_counter()
        run = common.Run(split)
        d = common.RUN / split / "match"
        C = {(r.model, r.policy, r.layout, int(r.budget_ms), int(r.batch), r.instance): json.loads(r.calls)
             for r in common.read_csv(d / "copies_calls.csv.gz").itertuples()}
        J = {(r.model, r.policy, r.layout, int(r.budget_ms), int(r.batch), r.instance): r.pred
             for r in common.read_csv(d / "copies_jobs.csv.gz").itertuples()}
        Bt = common.read_csv(d / "copies_batches.csv")
        Bt = Bt[Bt.arm == common.ARRIVAL]
        Bt = {(r.model, r.policy, r.layout, int(r.budget_ms), int(r.batch)): r._asdict() for r in Bt.itertuples()}
        policies = [p for p in (args.policy or list(TRANSFER)) if any(k[1] == p for k in Bt)]
        pred = {m: stored_prediction.StoredPrediction(split, m) for m in MODELS}
        for m in MODELS:
            pred[m]._curves
            pred[m].ex
        _W.update(run=run, pred=pred, calls=C, jobs=J, batches=Bt, limit=args.limit)
        print(f"{split}: inputs read in {time.perf_counter() - t0:.0f} s; policies {policies}", flush=True)
        n, bad, first = Counter(), Counter(), {}
        tasks = [(m, p, l) for m in MODELS for p in policies for l in run.layouts]
        with ProcessPoolExecutor(common.WORKERS, mp_context=get_context("fork")) as ex:
            for n_, b_, f_ in ex.map(task, tasks):
                n.update(n_); bad.update(b_)
                for k, v in f_.items():
                    first.setdefault(k, v)
        for w in n:
            print(f"  {w:40s} {n[w] - bad[w]:>7d} / {n[w]:<7d}" + (f"  FIRST DIFFERENCE: {first[w]}" if bad[w] else ""))
        print(f"{split}: {time.perf_counter() - t0:.0f} s", flush=True)
        failed |= any(bad.values())
    print("GATE C", "FAIL" if failed else "PASS")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
