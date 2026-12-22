"""Gate of the pairs-first baselines (design note 18): best pair first, Módos et al.'s pairs with a common regret level, and the
adapted Módos of the paper (a common share of each job's improvement) reproduce the run exactly.

    .venv/bin/python tests/gates/gate_pairs_first.py [--split validation|test] [--limit K]

Predictions, timing, margins and B' as in gate B. For et_q_plain and knn_euclid, every (layout, deadline, batch), exact:
  before sharing   PairsFirst(rule)'s plan before the spare time is shared = match/wf_plans.csv.gz (for_policy af_quality,
                   af_time): per job device, configuration, N, planned ms (a job without a call: N 0, 0 ms, its fixed pair)
  jobs             the planner's plan, executed (LaunchOrder, simulate.run, energy first) = match/jobs.csv.gz (arm
                   lgbm_huber_arrival): device, configuration, N_plan, N_launch, T_real (the count read, at most the last of the job's own
                   profile, as in gate B), q_deadline
  modos            Modos()'s plan executed = evidence/modos jobs.csv.gz, variant within:share: each job's value
  loss             batch losses at %.8g = data/results/numbers/batches.csv.gz, pairs_first_quality+* and pairs_first_modos+*
B' is that of each policy (the run used water-filling's, whose stored decision time these policies share).
Counted, not checked: how often a job is idle, the idle loop repeats, a pair changes in a later round, and an idle job ends up on
another configuration than its fixed pair.
"""
import argparse
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

from qubo_portfolio import gap, paths  # noqa: E402
from qubo_portfolio.execution import simulate  # noqa: E402
from qubo_portfolio.scheduling import waterfill  # noqa: E402
from qubo_portfolio.scheduling.baselines.modos import Modos  # noqa: E402
from qubo_portfolio.scheduling.baselines.pairs_first import PairsFirst, pairs_by_quality, pairs_by_time  # noqa: E402
from qubo_portfolio.scheduling.problem import calls  # noqa: E402
from qubo_portfolio.scheduling.sequencing import LaunchOrder  # noqa: E402

MODELS = {"et_q_plain": "forest", "knn_euclid": "knn"}
RULES = {"af_quality": pairs_by_quality, "af_time": pairs_by_time}
_W = {}


def task(args):
    model, layout = args
    run, truth, refs, wfp, jobs, modos = (_W[k] for k in ("run", "truth", "refs", "wfp", "jobs", "modos"))
    P, short = _W["pred"][model], MODELS[model]
    n, bad, first, info = Counter(), Counter(), {}, Counter()
    losses = {}

    def check(what, ok, where):
        n[what] += 1
        if not ok:
            bad[what] += 1
            first.setdefault(what, where)

    def execute(plan, batch):
        ex = simulate.run(LaunchOrder().schedule(plan, batch), batch, run.measured(batch))
        return {e.job: e for e in ex}, simulate.values(ex, batch, truth.reader(batch, "energy_first"))

    def loss(method, b, B, vals):
        losses[(f"{method}+{short}", layout, common.deadline_s(B), b)] = gap.batch_loss([gap.loss(v, *refs[j]) for j, v in vals.items()])

    for B in sorted(_W["budgets"]):
        for (k, b), _ in sorted(run.batches.items()):
            if k != len(run.layouts[layout]) or (_W["limit"] and b >= _W["limit"]):
                continue
            where = f"{run.split} {model} {layout} {B} batch {b}"
            for policy, rule in RULES.items():
                batch = run.batch(layout, B, b, run.planning_ms(B, model, policy, layout, b))
                rounds = []

                def chosen(prob, batch, rule=rule, rounds=rounds):
                    rounds.append((rule(prob, batch), prob.idle.copy()))
                    return rounds[-1][0]
                level = waterfill.level_search(batch, P, pairs=chosen)
                before = waterfill.lower_each_device(level.plan, level, batch, P)
                pairs, (fixed, idle) = batch.pairs(), rounds[-1]
                got = []
                for j, job in enumerate(batch.jobs):
                    got += [(job, c.device, c.configuration, c.N, batch.planned_ms(j, c)) for c in calls(before, job)] or [
                        (job, level.device[job], batch.configurations[pairs[fixed[j]][1]], 0, 0.0)]
                st = wfp.get((model, layout, B, b, policy), [])
                check(f"{policy}: before sharing (device, configuration, N, ms)", sorted(got) == sorted(st), f"{where}: {sorted(got)} vs {sorted(st)}")
                plan = PairsFirst(rule).plan(batch, P).plan
                by, vals = execute(plan, batch)
                for j, job in enumerate(batch.jobs):
                    c, e = calls(plan, job), by[job]
                    *s, L = jobs[(model, policy, layout, B, b)][job]
                    read = min(e.N_read, L - 1) if e.N_read >= 0 else -1   # stored as a row of the job's own profile (L rows)
                    mine = [c[0].device, c[0].configuration, c[0].N, e.N_launched, read, vals[job]]
                    check(f"{policy}: device, configuration, N_plan, N_launch, T_real, q", mine == s, f"{where} {job}: {mine} vs {s}")
                    if idle[j]:
                        info[f"{policy}: idle jobs"] += 1
                        info[f"{policy}: idle jobs sharing on another configuration"] += c[0].configuration != batch.configurations[pairs[fixed[j]][1]]
                info[f"{policy}: solves"] += 1
                info[f"{policy}: solves with an idle job"] += bool(idle.any())
                info[f"{policy}: solves whose idle loop repeated"] += len(rounds) > 1
                info[f"{policy}: solves with a pair changed in a later round (jobs with a call)"] += any(
                    a != z and not idle[j] for r, _ in rounds[:-1] for j, (a, z) in enumerate(zip(r, fixed)))
                if policy == "af_quality":
                    loss("pairs_first_quality", b, B, vals)
            batch = run.batch(layout, B, b, run.planning_ms(B, model, "af_time", layout, b))
            _, vals = execute(Modos().plan(batch, P).plan, batch)
            for job in batch.jobs:
                s = modos.get((model, layout, B, b, job))
                check("modos within:share: value", vals[job] == s, f"{where} {job}: {vals[job]} vs {s}")
            loss("pairs_first_modos", b, B, vals)
    return n, bad, first, info, losses


def read_inputs(run):
    wfp = defaultdict(list)
    W = common.read_csv(common.RUN / run.split / "match/wf_plans.csv.gz")
    for r in W[W.for_policy.isin(list(RULES)) & W.model.isin(list(MODELS))].itertuples():
        wfp[(r.model, r.layout, int(r.budget_ms), int(r.batch), r.for_policy)].append((r.instance, int(r.slot), r.configuration, int(r.N), float(r.t_ms)))
    jobs = defaultdict(dict)
    J = common.read_csv(common.RUN / run.split / "match/jobs.csv.gz")
    for r in J[(J.arm == common.ARRIVAL) & J.policy.isin(list(RULES)) & J.model.isin(list(MODELS))].itertuples():
        jobs[(r.model, r.policy, r.layout, int(r.budget_ms), int(r.batch))][r.instance] = (
            int(r.slot), r.configuration, int(r.N_plan), int(r.N_launch), int(r.T_real), float(r.q_deadline), int(r.L))
    M = common.read_csv(paths.MODOS / run.split / "jobs.csv.gz")
    modos = {(r.model, r.layout, int(r.budget_ms), int(r.batch), r.instance): float(r.value) for r in M[M.variant == "within:share"].itertuples()}
    return dict(wfp), jobs, modos


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--split", choices=list(common.SPLITS), action="append")
    a.add_argument("--limit", type=int, default=0, help="only batches below K (smoke)")
    args = a.parse_args()
    failed = False
    for split in args.split or list(common.SPLITS):
        t0 = time.perf_counter()
        run = common.Run(split)
        wfp, jobs, modos = read_inputs(run)
        _W.update(run=run, truth=common.Truth(run), refs=common.references(run), pred=common.predictions(run, tuple(MODELS)), wfp=wfp, jobs=jobs,
                  modos=modos, limit=args.limit, budgets=common.protocol()["budgets_ms"])
        print(f"{split}: inputs read in {time.perf_counter() - t0:.0f} s", flush=True)
        n, bad, first, info, losses = Counter(), Counter(), {}, Counter(), {}
        with ProcessPoolExecutor(min(common.WORKERS, 4), mp_context=get_context("fork")) as ex:
            for n_, b_, f_, i_, l_ in ex.map(task, [(m, l) for m in MODELS for l in run.layouts]):
                n.update(n_); bad.update(b_); info.update(i_); losses.update(l_)
                for k, v in f_.items():
                    first.setdefault(k, v)
        exported = common.exported_losses(run.tag)
        for key, v in sorted(losses.items()):
            what = "loss: " + key[0].split("+")[0]
            n[what] += 1
            if common.as_exported(v) != exported.get(key):
                bad[what] += 1
                first.setdefault(what, f"{key}: {common.as_exported(v)} vs {exported.get(key)}")
        for w in n:
            print(f"  {w:72s} {n[w] - bad[w]:>8d} / {n[w]:<8d}" + (f"  FIRST DIFFERENCE: {first[w]}" if bad[w] else ""))
        for w, x in info.items():
            print(f"  counted  {w:82s} {x:>8d}")
        if not args.limit:
            want = {f"{p}: before sharing (device, configuration, N, ms)": sum(k[4] == p for k in wfp) for p in RULES}
            want |= {f"{p}: device, configuration, N_plan, N_launch, T_real, q": sum(len(v) for k, v in jobs.items() if k[1] == p) for p in RULES}
            want["modos within:share: value"] = len(modos)
            for w, x in want.items():
                if n[w] != x:
                    failed = True
                    print(f"  {w}: {n[w]} checked, {x} stored")
        print(f"{split}: {time.perf_counter() - t0:.0f} s", flush=True)
        failed |= any(bad.values())
    print("GATE PAIRS-FIRST", "FAIL" if failed else "PASS")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
