"""Gate of the training mean's predictions (design note 15, §2): the run's best_single plans reproduced exactly.

    .venv/bin/python tests/gates/gate_training_mean.py [--split validation|test] [--limit K] [--part wf|copies]

Prediction: prediction.performance.training_mean on the training profiles; timing, margins and B' from prediction.timing.
  wf       best_single x minmax_wf, every (layout, deadline, batch) of match/jobs.csv.gz, at its own B':
             before sharing   WaterFilling(refine=(lower_each_device,)) = match/wf_plans.csv.gz (for_policy minmax_wf): per job the
                              device, configuration, N and planned ms
             after sharing    WaterFilling() = match/jobs.csv.gz: per job the device, configuration and N_plan; B - B' = start_ms
             executed         LaunchOrder, simulate.run, the energy-first reader = N_launch, T_real, q_deadline
             loss             the batch's reported loss (%.8g) = numbers/batches.csv.gz, method water_filling+training_mean
  copies   mean_copies of data/results/evidence/baselines/<split>/ (the run's paper_evidence baselines_20261216_*), at
           B' = B - local_search_charge(layout) - the batch's slowest feature extraction: LocalSearch() on the training mean
           = calls.csv.gz (per job the calls in the order taken: device, configuration, N, planned ms) and, executed and read
           gap first, jobs.csv.gz (value)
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

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

from qubo_portfolio import gap, paths  # noqa: E402
from qubo_portfolio.execution import simulate  # noqa: E402
from qubo_portfolio.prediction.performance import local_search_charge  # noqa: E402
from qubo_portfolio.scheduling import waterfill  # noqa: E402
from qubo_portfolio.scheduling.local_search import LocalSearch  # noqa: E402
from qubo_portfolio.scheduling.problem import calls  # noqa: E402
from qubo_portfolio.scheduling.sequencing import LaunchOrder  # noqa: E402

MODEL, WF, METHOD = "best_single", "minmax_wf", "water_filling+training_mean"
_W = {}


def tally():
    n, bad, first = Counter(), Counter(), {}

    def check(what, ok, where):
        n[what] += 1
        if not ok:
            bad[what] += 1
            first.setdefault(what, where)
    return (n, bad, first), check


def wf_task(layout):
    run, truth, pred, wfp, jobs, refs, exported = (_W[k] for k in ("run", "truth", "pred", "wfp", "jobs", "refs", "exported"))
    out, check = tally()
    for (l, B, b), st in sorted(jobs.items()):
        if l != layout or (_W["limit"] and b >= _W["limit"]):
            continue
        where = f"{run.split} {MODEL} {WF} {layout} {B} batch {b}"
        Bp = run.planning_ms(B, MODEL, WF, layout, b)
        check("wf: start = B - B'", all(float(B) - Bp == x[-1] for x in st), where)
        batch = run.batch(layout, B, b, Bp)
        before = waterfill.WaterFilling(refine=(waterfill.lower_each_device,)).plan(batch, pred).plan
        got = [(job, c.device, c.configuration, c.N, batch.planned_ms(j, c)) for j, job in enumerate(batch.jobs) for c in calls(before, job)]
        stored = wfp.get((layout, B, b), [])
        check("wf: before sharing", sorted(got) == sorted(stored), where + f": {sorted(got)} vs {sorted(stored)}")
        plan = waterfill.WaterFilling().plan(batch, pred).plan
        mine = [(job, c.device, c.configuration, c.N) for job in batch.jobs for c in calls(plan, job)]
        check("wf: after sharing", sorted(mine) == sorted(x[:4] for x in st), where + f": {sorted(mine)} vs {sorted(x[:4] for x in st)}")
        ex = simulate.run(LaunchOrder().schedule(plan, batch), batch, run.measured(batch))
        vals = simulate.values(ex, batch, truth.reader(batch, "energy_first"))
        by = {e.job: e for e in ex}
        losses = []
        for job, d, conf, N, Nl, T, q, L, _ in st:
            e = by[job]
            check("wf: N launched, N read, value", (e.N_launched, min(e.N_read, L - 1) if e.N_read >= 0 else -1, vals[job]) == (Nl, T, q),
                  where + f" {job}: {(e.N_launched, e.N_read, vals[job])} vs {(Nl, T, q)}")
            losses.append(gap.loss(vals[job], *refs[job]))
        key = (METHOD, layout, common.deadline_s(B), b)
        if key in exported:
            check("wf: reported loss", common.as_exported(gap.batch_loss(losses)) == exported[key],
                  where + f": {gap.batch_loss(losses)!r} vs {exported[key]}")
    return out


def copies_task(layout):
    run, truth, pred, C, V, charge = (_W[k] for k in ("run", "truth", "pred", "calls", "values", "charge"))
    out, check = tally()
    planner = LocalSearch()
    k = len(run.layouts[layout])
    for (l, B, b) in sorted({key[:3] for key in C}):
        if l != layout or (_W["limit"] and b >= _W["limit"]):
            continue
        where = f"{run.split} mean_copies {layout} {B} batch {b}"
        Bp = float(B) - charge[layout] - run.decision.features[(run.tag, k, b)]
        batch = run.batch(layout, B, b, Bp)
        info = planner.plan(batch, pred)
        ex = simulate.run(LaunchOrder().schedule(info.plan, batch), batch, run.measured(batch))
        vals = simulate.values(ex, batch, truth.reader(batch, "gap_first"))
        order = info.counts["order"]
        assert isinstance(order, dict)
        for j, job in enumerate(batch.jobs):
            mine = [[c.device, c.configuration, c.N, batch.planned_ms(j, c)] for c in order[job]]
            stored = C[(layout, B, b, job)]
            check("copies: calls of a job (in the order taken)", mine == stored, where + f" {job}: {mine} vs {stored}")
            check("copies: value", vals[job] == V[(layout, B, b, job)], where + f" {job}: {vals[job]!r} vs {V[(layout, B, b, job)]!r}")
    return out


def run_tasks(fn, layouts):
    n, bad, first = Counter(), Counter(), {}
    with ProcessPoolExecutor(common.WORKERS, mp_context=get_context("fork")) as ex:
        for n_, b_, f_ in ex.map(fn, layouts):
            n.update(n_); bad.update(b_)
            for k, v in f_.items():
                first.setdefault(k, v)
    for w in n:
        print(f"  {w:44s} {n[w] - bad[w]:>7d} / {n[w]:<7d}" + (f"  FIRST DIFFERENCE: {first[w]}" if bad[w] else ""), flush=True)
    return any(bad.values())


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--split", choices=list(common.SPLITS), action="append")
    a.add_argument("--part", choices=("wf", "copies"), action="append")
    a.add_argument("--limit", type=int, default=0, help="only batches below K (smoke)")
    args = a.parse_args()
    parts = args.part or ["wf", "copies"]
    failed = False
    for split in args.split or list(common.SPLITS):
        t0 = time.perf_counter()
        run = common.Run(split)
        pred = common.predictions(run, (MODEL,))[MODEL]
        _W.update(run=run, truth=common.Truth(run), pred=pred, limit=args.limit)
        print(f"{split}: inputs read in {time.perf_counter() - t0:.0f} s", flush=True)
        if "wf" in parts:
            d = common.RUN / split / "match"
            wfp = {}
            for r in common.read_csv(d / "wf_plans.csv.gz").itertuples():
                if r.model == MODEL and r.for_policy == WF:
                    wfp.setdefault((r.layout, int(r.budget_ms), int(r.batch)), []).append(
                        (r.instance, int(r.slot), r.configuration, int(r.N), float(r.t_ms)))
            J = common.read_csv(d / "jobs.csv.gz")
            J = J[(J.arm == common.ARRIVAL) & (J.policy == WF) & (J.model == MODEL)]
            jobs = {}
            for r in J.itertuples():
                jobs.setdefault((r.layout, int(r.budget_ms), int(r.batch)), []).append(
                    (r.instance, int(r.slot), r.configuration, int(r.N_plan), int(r.N_launch), int(r.T_real), float(r.q_deadline),
                     int(r.L), float(r.start_ms)))
            _W.update(wfp=wfp, jobs=jobs, refs=common.references(run), exported=common.exported_losses(run.tag))
            print(f"{split} wf: {len(jobs)} batches, {sum(map(len, jobs.values()))} jobs stored", flush=True)
            failed |= run_tasks(wf_task, list(run.layouts))
        if "copies" in parts:
            J = common.read_csv(paths.BASELINES / split / "jobs.csv.gz")
            C = common.read_csv(paths.BASELINES / split / "calls.csv.gz")
            J, C = J[J.policy == "mean_copies"], C[C.policy == "mean_copies"]
            _W.update(values={(r.layout, int(r.budget_ms), int(r.batch), r.instance): r.value for r in J.itertuples()},
                      calls={(r.layout, int(r.budget_ms), int(r.batch), r.instance): json.loads(r.calls) for r in C.itertuples()},
                      charge=local_search_charge(common.RUN))
            print(f"{split} copies: {len(_W['calls'])} jobs stored", flush=True)
            failed |= run_tasks(copies_task, list(run.layouts))
        print(f"{split}: {time.perf_counter() - t0:.0f} s", flush=True)
    print("GATE TRAINING MEAN", "FAIL" if failed else "PASS")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
