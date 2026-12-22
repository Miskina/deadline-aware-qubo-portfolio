"""Gate: the oracle over every N (evaluation/oracle.py) against the paper's stored one (design note 21). Test split only: the
study was never run on validation.

    GATE_WORKERS=2 .venv/bin/python tests/gates/gate_oracle.py [--limit K] [--out DIR] [--stored-only]

--limit K solves K batches of every layout and deadline, spread evenly over the batch numbers; without it, all 8,045.
--stored-only solves nothing. Solved batches are kept in --out, one file per layout and deadline, under a fingerprint of the
code, the timing, the batches and the library versions (not the profiles); a rerun solves only the missing ones. A batch stopped by the time limit is reported
and not kept: the limit depends on the machine's load, so the full run needs a quiet machine.

Exact, every line counted on its own:
  stored plans    planned time of every call; loads within B; the loss read gap first and energy first (at least one must hold)
  solved batches  loss, bound, programs, stopped, calls, no_call, each job's calls (another optimal plan counts as a difference)
  policies        no stored policy's batch loss below the bound
  summary.txt     every number but the seconds (full run only)
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from qubo_portfolio import gap, paths  # noqa: E402
from qubo_portfolio.data import portfolio, profiles  # noqa: E402
from qubo_portfolio.evaluation import oracle  # noqa: E402
from qubo_portfolio.scheduling.problem import RANK  # noqa: E402

STORED = paths.ORACLE / "test"
OUT = paths.REPO / "workflow/logs/gate_oracle"
KEY = ["layout", "budget_ms", "batch"]
FIELDS = ("loss", "bound", "programs", "stopped", "calls", "no_call")
ONE_CALL = [("best_single", "minmax_wf"), ("et_q_plain", "minmax_wf"), ("knn_euclid", "minmax_wf")]
SEVERAL = [("et_q_plain", "cp_Et"), ("knn_euclid", "cp_Et")]
G = {}


class Tally:
    def __init__(self):
        self.n, self.bad, self.first = Counter(), Counter(), {}

    def check(self, what, ok, where):
        self.n[what] += 1
        if not ok:
            self.bad[what] += 1
            self.first.setdefault(what, where)

    def lines(self):
        return [f"  {w:46s} {self.n[w] - self.bad[w]:>7d} / {self.n[w]:<7d}"
                + (f"  FIRST DIFFERENCE: {self.first[w]}" if self.bad[w] else "") for w in self.n]


def batch_jobs(layout, B, b):
    """The batch as the oracle's jobs: every pair whose measured set-up fits the whole deadline."""
    run, truth, refs = G["run"], G["truth"], G["refs"]
    accepts, jobs = portfolio.accepts(layout), []
    for name in run.batches[(len(run.layouts[layout]), b)]:
        i, pairs = run.position[name], []
        for c, configuration in enumerate(run.configurations):
            F, s = float(run.F[i, c]), float(run.s[i, c])
            if F <= B:
                p = truth.gaps[name][run.profile_set[configuration]]
                pairs += [oracle.Pair(p, int(d), configuration, F, s) for d in np.flatnonzero(accepts[c])]
        jobs.append(oracle.Job(tuple(pairs), float(run.v0[i]), *refs[name]))
    return jobs


def solve(task):
    layout, B, b = task
    jobs = batch_jobs(layout, B, b)
    t0 = time.perf_counter()
    r = oracle.solve(jobs, B, len(G["run"].layouts[layout]))
    calls = [[[c.pair.device, c.pair.configuration, c.N, c.pair.time_ms(c.N), c.copies] for c in r.plan if c.job == j]
             for j in range(len(jobs))]
    return dict(batch=b, loss=r.loss, bound=r.bound, programs=r.programs, stopped=int(r.stopped), calls=sum(c.copies for c in r.plan),
                no_call=sum(not c for c in calls), seconds=time.perf_counter() - t0, plan=calls)


def stored_plans(batches, calls, tally):
    """The stored plans read again, without solving: times, loads and the loss in both reading orders."""
    run, truth, refs = G["run"], G["truth"], G["refs"]
    for (layout, B, b), row in batches.items():
        where, load = f"{layout} {B} batch {b}", np.zeros(len(run.layouts[layout]))
        losses = {"gap first": [], "energy first": []}
        for name in run.batches[(len(run.layouts[layout]), b)]:
            i, draws = run.position[name], {o: [] for o in losses}
            for d, configuration, N, t, copies in calls[(layout, B, b, name)]:
                c, s = run.configurations.index(configuration), run.profile_set[configuration]
                tally.check("stored plans: time of a call", run.F[i, c] + run.s[i, c] * N == t, f"{where} {name}")
                load[d] += copies * t
                draws["gap first"] += [profiles.at(truth.gaps[name][s], N)] * copies
                draws["energy first"] += [gap.gap(profiles.at(truth.energy[name][s], N), *truth.bounds[name])] * copies
            for o, x in draws.items():
                value = float(np.sort(np.concatenate(x))[RANK - 1]) if x else run.v0[i]
                losses[o].append(float(gap.loss(value, *refs[name])))
        tally.check("stored plans: loads within B", load.max() <= B * (1 + oracle.LOAD_TOL), where)
        for o, x in losses.items():
            tally.check(f"stored plans: loss, {o}", max(x) == row.loss, f"{where}: {max(x)!r} vs {row.loss!r}")


def policy_losses():
    match = common.RUN / "test/match"
    j = common.read_csv(match / "jobs.csv.gz", usecols=["arm", "model", "policy", *KEY, "instance", "q_deadline"])
    j = j[(j.arm == common.ARRIVAL) & pd.Series(list(zip(j.model, j.policy)), index=j.index).isin(ONE_CALL)].drop(columns="arm")
    c = common.read_csv(match / "copies_jobs.csv.gz", usecols=["model", "policy", *KEY, "instance", "value"])
    c = c[pd.Series(list(zip(c.model, c.policy)), index=c.index).isin(SEVERAL)]
    x = pd.concat([j.rename(columns={"q_deadline": "value"}), c], ignore_index=True)
    refs = np.array([G["refs"][n] for n in x.instance])
    x["loss"] = gap.loss(x.value, refs[:, 0], refs[:, 1])
    x["budget_ms"] = x.budget_ms.astype(int)
    return x.groupby(["model", "policy", *KEY]).loss.max().reset_index()


def fingerprint():
    h = hashlib.sha256()
    src = paths.REPO / "src/qubo_portfolio"
    for f in (src / "evaluation/oracle.py", src / "gap.py", src / "data/profiles.py", src / "scheduling/shared.py",
              paths.PORTFOLIO, common.RUN / "batch_plan.csv", common.RUN / "test/estimates/estimates.csv"):
        h.update(f.read_bytes())
    h.update(f"{np.__version__} {scipy.__version__}".encode())
    return h.hexdigest()[:16]


def solve_cells(cells, out):
    """{(layout, B, batch): result}, read from `out` where already solved."""
    out.mkdir(parents=True, exist_ok=True)
    code, results, fresh, t0 = fingerprint(), {}, 0, time.perf_counter()
    with ProcessPoolExecutor(common.WORKERS, mp_context=mp.get_context("fork")) as ex:
        for n, ((layout, B), wanted) in enumerate(cells.items(), 1):
            file = out / f"{layout}_{B}.json"
            kept = json.loads(file.read_text()) if file.exists() else {}
            done = {r["batch"]: r for r in kept["results"]} if kept.get("code") == code else {}
            todo = [(layout, B, b) for b in wanted if b not in done]
            new = list(ex.map(solve, todo, chunksize=4))
            fresh += len(new)
            done.update({r["batch"]: r for r in new})
            if todo:
                part = file.with_suffix(".part")
                part.write_text(json.dumps(dict(code=code, results=[done[b] for b in sorted(done) if not done[b]["stopped"]])))
                part.replace(file)
            results.update({(layout, B, b): done[b] for b in wanted})
            print(f"  {n}/{len(cells)} {layout} {B}: {len(todo)} solved, {len(wanted) - len(todo)} kept, {time.perf_counter() - t0:.0f} s", flush=True)
    return results, fresh, time.perf_counter() - t0


def solved(results, batches, calls, tally):
    run, same_value = G["run"], 0
    for (layout, B, b), r in results.items():
        row, where = batches[(layout, B, b)], f"{layout} {B} batch {b}"
        for f in FIELDS:
            tally.check(f"solved: {f}", r[f] == getattr(row, f), f"{where}: {r[f]!r} vs {getattr(row, f)!r}")
        names = run.batches[(len(run.layouts[layout]), b)]
        same = [r["plan"][q] == calls[(layout, B, b, n)] for q, n in enumerate(names)]
        for n, ok in zip(names, same):
            tally.check("solved: calls of a job", ok, f"{where} {n}")
        same_value += not all(same) and r["loss"] == row.loss and r["bound"] == row.bound
    print(f"  batches with other calls but equal loss and bound: {same_value}")


def summary(results, policies, tally):
    """summary.txt written again from the solved batches, compared line by line without the seconds."""
    R = pd.DataFrame([dict(layout=l, budget_ms=B, **{f: r[f] for f in FIELDS}) for (l, B, _), r in results.items()])

    def pooled(x):
        return x.groupby(["layout", "budget_ms"]).loss.mean().groupby("budget_ms").mean()
    M = policies.groupby(["model", "policy"])[["layout", "budget_ms", "loss"]].apply(pooled)
    below = int(policies.below.sum())
    mine = "\n".join([
        f"{len(R)} batches (test); stopped by the {oracle.LIMIT_S:.0f} s limit: {int(R.stopped.sum())}; largest loss - bound "
        f"{float((R.loss - R.bound).max()):.2e}; jobs without a call {int(R.no_call.sum())}; calls per batch {R.calls.mean():.2f}",
        f'CHECK no stored policy beats the bound: {"FAIL" if below else "PASS"} ({len(policies)} policy batches, {below} below)',
        "mean loss (%), mean of the layouts' means",
        "oracle, every N".ljust(34) + pooled(R).round(4).to_string().replace("\n", " | "), M.round(4).to_string()]).split("\n")
    stored = re.sub(r", \d+ s;", ";", (STORED / "summary.txt").read_text(), count=1)
    stored = re.sub(r" seconds per batch median [\d.]+, max [\d.]+;", "", stored, count=1).rstrip("\n").split("\n")
    for i in range(max(len(mine), len(stored))):
        a, b = (x[i].rstrip() if i < len(x) else None for x in (mine, stored))
        tally.check("summary.txt: lines", a == b, f"{a!r} vs {b!r}")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--limit", type=int, default=0)
    a.add_argument("--out", type=Path, default=OUT)
    a.add_argument("--stored-only", action="store_true")
    args = a.parse_args()
    t0 = time.perf_counter()
    run = common.Run("test")
    G.update(run=run, truth=common.Truth(run), refs=common.references(run))
    batches = {(r.layout, int(r.budget_ms), int(r.batch)): r for r in common.read_csv(STORED / "batches.csv").itertuples()}
    calls = {(r.layout, int(r.budget_ms), int(r.batch), r.instance): json.loads(r.calls)
             for r in common.read_csv(STORED / "calls.csv.gz").itertuples()}
    print(f"test: {len(run.names)} instances, {len(batches)} stored batches, read in {time.perf_counter() - t0:.0f} s", flush=True)
    tally = Tally()
    expected = {(l, B, b) for l in run.layouts for B in common.protocol()["budgets_ms"] if B >= 500
                for k, b in run.batches if k == len(run.layouts[l])}
    tally.check("stored batches = the run's", set(batches) == expected, f"{len(batches)} vs {len(expected)}")
    stored_plans(batches, calls, tally)
    order_ok = any(tally.bad[f"stored plans: loss, {o}"] == 0 for o in ("gap first", "energy first"))
    if not args.stored_only:
        cells = {}
        for layout, B, b in batches:
            cells.setdefault((layout, B), []).append(b)
        if args.limit:
            cells = {c: sorted({bs[int(i)] for i in np.linspace(0, len(bs) - 1, args.limit)}) for c, bs in cells.items()}
        results, fresh, wall = solve_cells(cells, args.out)
        seconds = np.array([r["seconds"] for r in results.values()])
        programs = sum(r["programs"] for r in results.values())
        print(f"  solved {fresh} now, wall {wall:.0f} s with {common.WORKERS} workers; seconds per batch: mean {seconds.mean():.3f}, median "
              f"{np.median(seconds):.3f}, max {seconds.max():.2f}; per program {seconds.sum() / programs:.4f}; "
              f"all {len(batches)} batches at this mean: {seconds.mean() * len(batches) / 60:.1f} worker-minutes")
        for where in [k for k, r in results.items() if r["stopped"]]:
            print(f"  STOPPED by the {oracle.LIMIT_S:.0f} s limit: {where}")
        solved(results, batches, calls, tally)
        P = policy_losses()
        P = P[[k in results for k in zip(P.layout, P.budget_ms, P.batch)]].copy()
        P["below"] = oracle.below_bound(P.loss, [results[k]["bound"] for k in zip(P.layout, P.budget_ms, P.batch)])
        for r in P.itertuples():
            tally.check("policies: not below the bound", not r.below, f"{r.model} {r.policy} {r.layout} {r.budget_ms} batch {r.batch}")
        if len(results) == len(batches):
            summary(results, P, tally)
    print("\n".join(tally.lines()))
    failed = not order_ok or any(n for w, n in tally.bad.items() if not w.startswith("stored plans: loss, "))
    scope = "stored plans only" if args.stored_only else f"sample, {args.limit} per cell" if args.limit else "full"
    print(f"{time.perf_counter() - t0:.0f} s\nGATE ORACLE ({scope})", "FAIL" if failed else "PASS")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
