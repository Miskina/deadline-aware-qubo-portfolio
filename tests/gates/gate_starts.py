"""Gate of the local search's other starts (design note 15, §1): the run's start test reproduced exactly.

    .venv/bin/python tests/gates/gate_starts.py [--split validation|test] [--limit K] [--start empty|first_pass|wf]

For et_q_plain and knn_euclid, every (layout, deadline, batch) stored in data/results/evidence/start/<split>/ (the run's
copies_explore/results/start_test_20261216_*), at the chosen policy's B' (cp_Et):
  empty        LocalSearch from EmptyStart (starts.empty_start), with transfers
  first_pass   FirstPass: Repair from the empty start, no step of the search
  wf           LocalSearch() (the stored chosen policy), as a control of the gate itself
each plan sequenced by LaunchOrder, run by simulate.run on the measured timing and read gap first (as gate A's copies), against
  jobs.csv.gz    per job the value and the number of calls
  plans.csv.gz   per batch V-hat (emax) and the moves (moves + transfers)
Exact, no tolerance.
"""
import argparse
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

from qubo_portfolio import paths  # noqa: E402
from qubo_portfolio.execution import simulate  # noqa: E402
from qubo_portfolio.scheduling.local_search import LocalSearch  # noqa: E402
from qubo_portfolio.scheduling.sequencing import LaunchOrder  # noqa: E402
from qubo_portfolio.scheduling.starts import STARTS  # noqa: E402

MODELS = ("et_q_plain", "knn_euclid")
POLICY = "cp_Et"
PLANNERS = {**STARTS, "wf": LocalSearch}
_W = {}


def task(args):
    model, start, layout = args
    run, truth, pred, J, P = (_W[k] for k in ("run", "truth", "pred", "jobs", "plans"))
    planner = PLANNERS[start]()
    n, bad, first = Counter(), Counter(), {}

    def check(what, ok, where):
        n[what] += 1
        if not ok:
            bad[what] += 1
            first.setdefault(what, where)
    for (m, s, l, B, b), (emax, moves) in sorted(P.items()):
        if (m, s, l) != (model, start, layout) or (_W["limit"] and b >= _W["limit"]):
            continue
        where = f"{run.split} {model} {start} {layout} {B} batch {b}"
        batch = run.batch(layout, B, b, run.planning_ms(B, model, POLICY, layout, b))
        info = planner.plan(batch, pred[model])
        check(f"{start}: V-hat", info.value == emax, where + f": {info.value!r} vs {emax!r}")
        check(f"{start}: moves", info.counts["moves"] + info.counts["transfers"] == moves, where)
        executed = simulate.run(LaunchOrder().schedule(info.plan, batch), batch, run.measured(batch))
        vals = simulate.values(executed, batch, truth.reader(batch, "gap_first"))
        for job in batch.jobs:
            v, c = J[(model, start, layout, B, b, job)]
            check(f"{start}: number of calls", len(info.plan[job]) == c, where + f" {job}")
            check(f"{start}: value", vals[job] == v, where + f" {job}: {vals[job]!r} vs {v!r}")
    return n, bad, first


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--split", choices=list(common.SPLITS), action="append")
    a.add_argument("--start", choices=list(PLANNERS), action="append")
    a.add_argument("--limit", type=int, default=0, help="only batches below K (smoke)")
    args = a.parse_args()
    starts = args.start or list(PLANNERS)
    failed = False
    for split in args.split or list(common.SPLITS):
        t0 = time.perf_counter()
        run = common.Run(split)
        jobs = common.read_csv(paths.START_TEST / split / "jobs.csv.gz")
        plans = common.read_csv(paths.START_TEST / split / "plans.csv.gz")
        J = {(r.model, r.start, r.layout, int(r.budget_ms), int(r.batch), r.instance): (r.value, int(r.calls)) for r in jobs.itertuples()}
        P = {(r.model, r.start, r.layout, int(r.budget_ms), int(r.batch)): (r.emax, int(r.moves)) for r in plans.itertuples()}
        _W.update(run=run, truth=common.Truth(run), pred=common.predictions(run, MODELS), jobs=J, plans=P, limit=args.limit)
        print(f"{split}: inputs read in {time.perf_counter() - t0:.0f} s; {len(P)} plans, {len(J)} jobs stored", flush=True)
        n, bad, first = Counter(), Counter(), {}
        tasks = [(m, s, l) for m in MODELS for s in starts for l in run.layouts]
        with ProcessPoolExecutor(common.WORKERS, mp_context=get_context("fork")) as ex:
            for n_, b_, f_ in ex.map(task, tasks):
                n.update(n_); bad.update(b_)
                for k, v in f_.items():
                    first.setdefault(k, v)
        for w in sorted(n):
            print(f"  {w:30s} {n[w] - bad[w]:>7d} / {n[w]:<7d}" + (f"  FIRST DIFFERENCE: {first[w]}" if bad[w] else ""))
        expected = sum(1 for k in P if k[1] in starts and (not args.limit or k[4] < args.limit))
        done = sum(n[w] for w in n if w.endswith("V-hat"))
        if done != expected:
            print(f"  plans checked {done} != stored {expected}")
            failed = True
        print(f"{split}: {time.perf_counter() - t0:.0f} s", flush=True)
        failed |= any(bad.values())
    print("GATE STARTS", "FAIL" if failed else "PASS")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
