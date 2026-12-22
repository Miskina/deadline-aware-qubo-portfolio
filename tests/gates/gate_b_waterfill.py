"""Gate B: water-filling reproduces the run's plans exactly, before and after the spare time is shared.

    .venv/bin/python tests/gates/gate_b_waterfill.py [--split validation|test] [--limit K]

Predictions: prediction.performance (Part 3) from the converted models; timing, margins and B' from prediction.timing.
For et_q_plain and knn_euclid, every (layout, deadline, batch) of the split:
  before sharing   the level search (all_pairs) and lower_each_device, i.e. WaterFilling(refine=(lower_each_device,)), at the B' of
                   minmax_wf and at the B' of each copies policy (the local search's start), against match/wf_plans.csv.gz
                   (for_policy): per job the device, configuration, N and planned ms, exact
  after sharing    share_as_run on that plan at the B' of minmax_wf against match/jobs.csv.gz (arm lgbm_huber_arrival,
                   minmax_wf): per job the device, configuration and N_plan, exact; WaterFilling() (default: lower_each_device, share_as_run) gives the same plan;
                   then the plan executed (LaunchOrder, simulate.run, the energy-first reader) against N_launch, T_real and
                   q_deadline, exact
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

from qubo_portfolio.execution import simulate  # noqa: E402
from qubo_portfolio.scheduling import waterfill  # noqa: E402
from qubo_portfolio.scheduling.problem import calls  # noqa: E402
from qubo_portfolio.scheduling.sequencing import LaunchOrder  # noqa: E402

MODELS = ("et_q_plain", "knn_euclid")
START_FOR = ("cp_Et", "cp_E")
_W = {}


def task(args):
    model, layout = args
    run, truth, pred, wfp, jobs = (_W[k] for k in ("run", "truth", "pred", "wfp", "jobs"))
    P = pred[model]
    n, bad, first = Counter(), Counter(), {}

    def check(what, ok, where):
        n[what] += 1
        if not ok:
            bad[what] += 1
            first.setdefault(what, where)
    for B in sorted(run.budgets):
        for (k, b), names in sorted(run.batches.items()):
            if k != len(run.layouts[layout]) or (_W["limit"] and b >= _W["limit"]):
                continue
            where = f"{run.split} {model} {layout} {B} batch {b}"
            for policy in ("minmax_wf", *START_FOR):
                Bp = run.planning_ms(B, model, policy, layout, b)
                if Bp < 1.0 and policy != "minmax_wf":
                    continue
                batch = run.batch(layout, B, b, Bp)
                level = waterfill.level_search(batch, P)
                start = waterfill.lower_each_device(level.plan, level, batch, P)
                stored = wfp.get((model, layout, B, b, policy))
                got = [(job, c.device, c.configuration, c.N, batch.planned_ms(j, c)) for j, job in enumerate(batch.jobs)
                       for c in calls(start, job)]
                check(f"before sharing ({'minmax_wf' if policy == 'minmax_wf' else 'copies start'})",
                      stored is not None and sorted(got) == sorted(stored), where + f" {policy}: {sorted(got)} vs {sorted(stored or [])}")
                if policy != "minmax_wf":
                    continue
                st = jobs[(model, layout, B, b)]
                shared = waterfill.share_as_run(start, level, batch, P)
                mine = [(j, c.device, c.configuration, c.N) for j in batch.jobs for c in calls(shared, j)]
                check("after sharing (device, configuration, N)", sorted(mine) == sorted(x[:4] for x in st),
                      where + f": {sorted(mine)} vs {sorted(x[:4] for x in st)}")
                plan = waterfill.WaterFilling().plan(batch, P).plan
                check("planner (default) = level search + rules", plan == shared, where)
                ex = simulate.run(LaunchOrder().schedule(plan, batch), batch, run.measured(batch))
                vals = simulate.values(ex, batch, truth.reader(batch, "energy_first"))
                by = {e.job: e for e in ex}
                for job, d, conf, N, share, Nl, T, q, L in st:
                    e = by[job]
                    check("executed: N launched, N read, value", (e.N_launched, min(e.N_read, L - 1) if e.N_read >= 0 else -1, vals[job]) == (Nl, T, q),
                          where + f" {job}: {(e.N_launched, e.N_read, vals[job])} vs {(Nl, T, q)}")
    return n, bad, first


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--split", choices=list(common.SPLITS), action="append")
    a.add_argument("--limit", type=int, default=0, help="only batches below K (smoke)")
    args = a.parse_args()
    failed = False
    for split in args.split or list(common.SPLITS):
        t0 = time.perf_counter()
        run = common.Run(split)
        run.budgets = common.protocol()["budgets_ms"]
        wf = common.read_csv(common.RUN / split / "match/wf_plans.csv.gz")
        wfp = {}
        for r in wf.itertuples():
            wfp.setdefault((r.model, r.layout, int(r.budget_ms), int(r.batch), r.for_policy), []).append(
                (r.instance, int(r.slot), r.configuration, int(r.N), float(r.t_ms)))
        J = common.read_csv(common.RUN / split / "match/jobs.csv.gz")
        J = J[(J.arm == common.ARRIVAL) & (J.policy == "minmax_wf") & J.model.isin(MODELS)]
        jobs = {}
        for r in J.itertuples():
            jobs.setdefault((r.model, r.layout, int(r.budget_ms), int(r.batch)), []).append(
                (r.instance, int(r.slot), r.configuration, int(r.N_plan), float(r.job_budget_ms), int(r.N_launch), int(r.T_real), float(r.q_deadline), int(r.L)))
        pred = common.predictions(run, MODELS)
        _W.update(run=run, truth=common.Truth(run), pred=pred, wfp=wfp, jobs=jobs, limit=args.limit)
        print(f"{split}: inputs read in {time.perf_counter() - t0:.0f} s", flush=True)
        n, bad, first = Counter(), Counter(), {}
        with ProcessPoolExecutor(common.WORKERS, mp_context=get_context("fork")) as ex:
            for n_, b_, f_ in ex.map(task, [(m, l) for m in MODELS for l in run.layouts]):
                n.update(n_); bad.update(b_)
                for k, v in f_.items():
                    first.setdefault(k, v)
        for w in n:
            print(f"  {w:48s} {n[w] - bad[w]:>7d} / {n[w]:<7d}" + (f"  FIRST DIFFERENCE: {first[w]}" if bad[w] else ""))
        print(f"{split}: {time.perf_counter() - t0:.0f} s", flush=True)
        failed |= any(bad.values())
    print("GATE B", "FAIL" if failed else "PASS")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
