"""Gate of the one-call baselines (design note 16): the point predictions at B', greedy, job by job, the single-algorithm queues,
the single best solver and the local search from the greedy start reproduce the run exactly.

    .venv/bin/python tests/gates/gate_one_call.py [--split validation|test] [--limit K]

Predictions: prediction.performance (Part 3) for et_q_plain (Forest), knn_euclid (NearestNeighbours) and best_single
(TrainingMean); the point values at B' by prediction.point.RunPointValues; timing, margins and B' from prediction.timing and the
run's decision times. Every (layout, deadline, batch) of the split, exact:
  arrival     predictions/arrival/<model>.csv.gz, solvers greedy and indep: score and budget_eff_ms of every row
  plans       match/jobs.csv.gz (arm lgbm_huber_arrival): greedy and indep_size x the three models (HardwareAwareGreedy,
              JobByJob with the run's couplings), single_<a> x queue (AlgorithmQueue): per job slot, configuration, N_plan; then
              LaunchOrder + simulate.run (measured timing, energy-first values): N_launch, T_real, q_deadline
  loss        their batch losses at %.8g = data/results/numbers/batches.csv.gz (greedy+*, independent_by_size+*, queue+*)
  SBS         validation: pick_single_best on those losses = line 2 of sim_numbers.txt (paths.SIM_NUMBERS)
  start       LocalSearch from GreedyStart (greedy at its own B', then each call cut back), cp_Et's B', et_q_plain and knn_euclid:
              evidence/start jobs.csv.gz rows greedy (value read gap first, number of calls), plans.csv.gz (emax, moves +
              transfers); batch losses = copies_from_greedy+* of batches.csv.gz
The own-length cap (DEPARTURES F1) is on, as run: the own ends are the instances' stored profile ends.
"""
import argparse
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import cast

import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

from qubo_portfolio import gap, paths  # noqa: E402
from qubo_portfolio.execution import simulate  # noqa: E402
from qubo_portfolio.data import portfolio  # noqa: E402
from qubo_portfolio.fitting.single_best import pick_single_best  # noqa: E402
from qubo_portfolio.prediction import timing  # noqa: E402
from qubo_portfolio.prediction.point import RunPointValues  # noqa: E402
from qubo_portfolio.scheduling.baselines import AlgorithmQueue, GreedyStart, HardwareAwareGreedy, JobByJob  # noqa: E402
from qubo_portfolio.scheduling.local_search import LocalSearch  # noqa: E402
from qubo_portfolio.scheduling.problem import calls  # noqa: E402
from qubo_portfolio.scheduling.sequencing import LaunchOrder  # noqa: E402

MODELS = {"et_q_plain": "forest", "knn_euclid": "knn", "best_single": "training_mean"}
SOLVER_POLICY = {"greedy": "greedy", "indep": "indep"}   # the policy whose decision time a solver's arrival predictions used
POLICIES = {"greedy": "greedy", "indep_size": "independent_by_size"}
START_MODELS = ("et_q_plain", "knn_euclid")
_W = {}


def predictions(run):
    """{model: RunPointValues} of the three predictors for the split's instances (best_single: the uniform weighting, the run's
    point values of the training mean)."""
    return {m: RunPointValues(p) for m, p in common.predictions(run, tuple(MODELS), uniform_weights=True).items()}


def cells(run, layouts=None):
    """(layout, B, b, jobs) of every batch of the split."""
    for layout in layouts or run.layouts:
        for B in sorted(_W["budgets"]):
            for (k, b), names in sorted(run.batches.items()):
                if k == len(run.layouts[layout]) and not (_W.get("limit") and b >= _W["limit"]):
                    yield layout, int(B), b, names


def execute(run, truth, batch, plan, order):
    ex = simulate.run(LaunchOrder().schedule(plan, batch), batch, run.measured(batch))
    return {e.job: e for e in ex}, simulate.values(ex, batch, truth.reader(batch, order))


def task(layout):
    run, truth, pred, refs = (_W[k] for k in ("run", "truth", "pred", "refs"))
    arrival, stored, start_jobs, start_plans = (_W[k] for k in ("arrival", "jobs", "start_jobs", "start_plans"))
    n, bad, first = Counter(), Counter(), {}
    losses: dict[tuple[str, str, str, int], float] = {}

    def check(what, ok, where):
        n[what] += 1
        if not ok:
            bad[what] += 1
            first.setdefault(what, where)

    def own_end(job, conf):
        return truth.energy[job][run.profile_set[conf]].end

    def one_call(method, b, batch, plan, rows, where):
        by, vals = execute(run, truth, batch, plan, "energy_first")
        for job in batch.jobs:
            c = calls(plan, job)
            e = by[job]
            mine = (c[0].device, c[0].configuration, c[0].N, e.N_launched, e.N_read, vals[job])
            check(f"{method.split('+')[0]}: slot, configuration, N_plan, N_launch, T_real, q_deadline", mine == rows.get(job),
                  where + f" {job}: {mine} vs {rows.get(job)}")
        losses[(method, layout, common.deadline_s(batch.deadline_ms), b)] = gap.batch_loss(
            [gap.loss(vals[j], *refs[j]) for j in batch.jobs])

    couplings, singles = _W["couplings"], _W["singles"]
    for layout_, B, b, names in cells(run, [layout]):
        where = f"{run.split} {layout} {B} batch {b}"
        for model, short in MODELS.items():
            P = pred[model]
            for solver, policy in SOLVER_POLICY.items():
                batch = run.batch(layout, B, b, run.planning_ms(B, model, policy, layout, b))
                V = P.point_values(batch)
                for j, job in enumerate(batch.jobs):
                    for c, conf in enumerate(batch.configurations):
                        st = arrival[model].get((layout, solver, job, conf, B))
                        check("arrival: score, budget_eff_ms", st == (V[j, c], batch.planning_ms),
                              f"{where} {model} {solver} {job} {conf}: {(V[j, c], batch.planning_ms)} vs {st}")
            for policy, planner in (("greedy", HardwareAwareGreedy(own_end)), ("indep_size", JobByJob(couplings, own_end))):
                batch = run.batch(layout, B, b, run.planning_ms(B, model, policy, layout, b))
                plan = planner.plan(batch, P).plan
                one_call(f"{POLICIES[policy]}+{short}", b, batch, plan, stored.get((model, policy, layout, B, b), {}), f"{where} {model} {policy} batch {b}")
        for a, conf_of in singles.items():
            batch = run.batch(layout, B, b, run.planning_ms(B, f"single_{a}", "queue", layout, b))
            plan = AlgorithmQueue(a, conf_of, own_end).plan(batch, pred["et_q_plain"]).plan
            one_call(f"queue+{a}", b, batch, plan, stored.get((f"single_{a}", "queue", layout, B, b), {}), f"{where} single_{a} batch {b}")
        for model in START_MODELS:
            g_ms = run.planning_ms(B, model, "greedy", layout, b)
            batch = run.batch(layout, B, b, run.planning_ms(B, model, "cp_Et", layout, b))
            info = LocalSearch(start=GreedyStart(HardwareAwareGreedy(own_end), g_ms)).plan(batch, pred[model])
            _, vals = execute(run, truth, batch, info.plan, "gap_first")
            for job in batch.jobs:
                mine = (vals[job], len(calls(info.plan, job)))
                st = start_jobs.get((model, layout, B, b, job))
                check("greedy start: value (gap first), calls", mine == st, f"{where} {model} {job}: {mine} vs {st}")
            mine = (info.value, cast(int, info.counts["moves"]) + cast(int, info.counts["transfers"]))
            st = start_plans.get((model, layout, B, b))
            check("greedy start: emax, moves + transfers", mine == st, f"{where} {model}: {mine} vs {st}")
            losses[(f"copies_from_greedy+{MODELS[model]}", layout, common.deadline_s(B), b)] = gap.batch_loss(
                [gap.loss(vals[j], *refs[j]) for j in batch.jobs])
    return n, bad, first, losses


def read_inputs(run):
    """The stored files the gate compares with."""
    arrival = {}
    for m in MODELS:
        a = common.read_csv(common.RUN / run.split / f"predictions/arrival/{m}.csv.gz")
        a = a[a.solver.isin(list(SOLVER_POLICY)) & (a.window == 1)]
        arrival[m] = {(r.layout, r.solver, r.instance, r.configuration, int(r.budget_ms)): (r.score, r.budget_eff_ms) for r in a.itertuples()}
    J = common.read_csv(common.RUN / run.split / "match/jobs.csv.gz")
    J = J[(J.arm == common.ARRIVAL) & ((J.model.isin(list(MODELS)) & J.policy.isin(list(POLICIES)))
                                       | (J.model.str.startswith("single_") & (J.policy == "queue")))]
    jobs = defaultdict(dict)
    for r in J.itertuples():
        jobs[(r.model, r.policy, r.layout, int(r.budget_ms), int(r.batch))][r.instance] = (
            int(r.slot), r.configuration, int(r.N_plan), int(r.N_launch), int(r.T_real), r.q_deadline)
    S = common.read_csv(paths.START_TEST / run.split / "jobs.csv.gz")
    S = S[S.start == "greedy"]
    start_jobs = {(r.model, r.layout, int(r.budget_ms), int(r.batch), r.instance): (r.value, int(r.calls)) for r in S.itertuples()}
    Q = common.read_csv(paths.START_TEST / run.split / "plans.csv.gz")
    Q = Q[Q.start == "greedy"]
    start_plans = {(r.model, r.layout, int(r.budget_ms), int(r.batch)): (r.emax, int(r.moves)) for r in Q.itertuples()}
    return arrival, dict(jobs), start_jobs, start_plans


def sbs_line(losses):
    """Line 2 of sim_numbers.txt from the validation losses of the queues, as exported (%.8g)."""
    by = defaultdict(list)
    for (method, layout, d, _), v in losses.items():
        if method.startswith("queue+"):
            by[(layout, float(d), method[6:])].append(float(common.as_exported(v)))
    pick = pick_single_best(by)
    s = pd.Series({k: v for k, v in sorted(pick.items())})
    s.index = pd.MultiIndex.from_tuples(list(s.index), names=["layout", "deadline_s"])
    return "single best solver, chosen on validation: " + s.unstack().to_string().replace("\n", " | ")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--split", choices=list(common.SPLITS), action="append")
    a.add_argument("--limit", type=int, default=0, help="only batches below K (smoke)")
    args = a.parse_args()
    failed = False
    singles = portfolio.singles()
    for split in args.split or list(common.SPLITS):
        t0 = time.perf_counter()
        run = common.Run(split)
        _W.update(limit=args.limit, budgets=common.protocol()["budgets_ms"])
        pred = predictions(run)
        sizes = timing.run_sizes(run.names, [run.pool[x] for x in run.names])
        couplings = dict(zip(run.names, sizes.m.astype(int)))
        for m, P in pred.items():
            t1 = time.perf_counter()
            req = []
            for layout, B, b, _ in cells(run):
                for policy in (*SOLVER_POLICY.values(), "indep_size"):
                    req += P.requests(run.batch(layout, B, b, run.planning_ms(B, m, policy, layout, b)))
            P.prepare(req)
            print(f"  {m}: {len(req)} point values prepared in {time.perf_counter() - t1:.0f} s", flush=True)
        arrival, jobs, start_jobs, start_plans = read_inputs(run)
        _W.update(run=run, truth=common.Truth(run), pred=pred, refs=common.references(run), arrival=arrival, jobs=jobs,
                  start_jobs=start_jobs, start_plans=start_plans, couplings=couplings, singles=singles)
        print(f"{split}: inputs read in {time.perf_counter() - t0:.0f} s", flush=True)
        n, bad, first, losses = Counter(), Counter(), {}, {}
        with ProcessPoolExecutor(min(common.WORKERS, 4), mp_context=get_context("fork")) as ex:
            for n_, b_, f_, l_ in ex.map(task, list(run.layouts)):
                n.update(n_); bad.update(b_); losses.update(l_)
                for k, v in f_.items():
                    first.setdefault(k, v)
        exported = common.exported_losses(run.tag)
        for key, v in sorted(losses.items()):
            what = "loss: " + key[0].split("+")[0]
            n[what] += 1
            if common.as_exported(v) != exported.get(key):
                bad[what] += 1
                first.setdefault(what, f"{key}: {common.as_exported(v)} vs {exported.get(key)}")
        if split == "validation" and not args.limit:
            line = sbs_line(losses)
            stored = paths.SIM_NUMBERS.read_text().splitlines()[1]
            n["SBS table (sim_numbers.txt line 2)"] += 1
            if line != stored:
                bad["SBS table (sim_numbers.txt line 2)"] += 1
                first["SBS table (sim_numbers.txt line 2)"] = f"{line!r} vs {stored!r}"
            print("  " + line)
        for w in n:
            print(f"  {w:72s} {n[w] - bad[w]:>8d} / {n[w]:<8d}" + (f"  FIRST DIFFERENCE: {first[w]}" if bad[w] else ""))
        print(f"{split}: {time.perf_counter() - t0:.0f} s", flush=True)
        failed |= any(bad.values())
    print("GATE ONE-CALL", "FAIL" if failed else "PASS")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
