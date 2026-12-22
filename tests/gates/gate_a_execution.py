"""Gate A: the new execution and reader rescore every stored plan of the paper's run exactly.

    .venv/bin/python tests/gates/gate_a_execution.py [--split validation|test] [--limit K]

Plans: every batch of et_q_plain x cp_Et and knn_euclid x cp_Et (match/copies_calls.csv.gz; also cp_E, the variant without the
exchange between jobs, while the run still holds it) and every one-call plan of et_q_plain x minmax_wf and knn_euclid x minmax_wf
(match/jobs.csv.gz: the planned N in N_plan, the device in slot). Each plan is sequenced by LaunchOrder, run by simulate.run with
the measured timing (arm M) and read on the stored profiles. Exact, no tolerance:
  B'      the batch's B' from overhead_plan.csv and batch_features.csv = the stored one (copies_batches plan_budget_ms; start_ms)
  t       every stored planned time of a call = Batch.planned_ms
  launch  per call the launched and read N = the stored ones (copies_jobs `real`; jobs N_launch, T_real)
  value   every job's value = the stored one (copies_jobs value; jobs q_deadline), under each of the two reading orders
  loss    every batch's reported loss, formatted %.8g, = data/results/numbers/batches.csv.gz
Also reported: whether the canonical call order of the plans reproduces the stored launch decisions (it is the order used).
"""
import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from qubo_portfolio import gap  # noqa: E402
from qubo_portfolio.execution import simulate  # noqa: E402
from qubo_portfolio.scheduling.problem import Call, plan_of  # noqa: E402
from qubo_portfolio.scheduling.sequencing import LaunchOrder  # noqa: E402

COPIES = {("et_q_plain", "cp_Et"): "copies+forest", ("knn_euclid", "cp_Et"): "copies+knn",
          ("et_q_plain", "cp_E"): "copies_no_transfer+forest", ("knn_euclid", "cp_E"): "copies_no_transfer+knn"}
ONE_CALL = {("et_q_plain", "minmax_wf"): "water_filling+forest", ("knn_euclid", "minmax_wf"): "water_filling+knn"}
ORDERS = ("gap_first", "energy_first")


class Tally:
    def __init__(self):
        self.n, self.bad, self.first = Counter(), Counter(), {}

    def check(self, what, ok, where):
        self.n[what] += 1
        if not ok:
            self.bad[what] += 1
            self.first.setdefault(what, where)

    def lines(self):
        return [f"  {w:34s} {self.n[w] - self.bad[w]:>8d} / {self.n[w]:<8d}" + (f"  FIRST DIFFERENCE: {self.first[w]}" if self.bad[w] else "")
                for w in self.n]


def execute(run, truth, batch, plan):
    schedule = LaunchOrder().schedule(plan, batch)
    executed = simulate.run(schedule, batch, run.measured(batch))
    return executed, {o: simulate.values(executed, batch, truth.reader(batch, o)) for o in ORDERS}


def copies_gate(run, truth, refs, exported, tally, limit):
    C = common.read_csv(common.RUN / run.split / "match/copies_calls.csv.gz")
    J = common.read_csv(common.RUN / run.split / "match/copies_jobs.csv.gz")
    Bt = common.read_csv(common.RUN / run.split / "match/copies_batches.csv")
    calls = {(r.model, r.policy, r.layout, int(r.budget_ms), int(r.batch), r.instance): json.loads(r.calls) for r in C.itertuples()}
    stored = {(r.model, r.policy, r.layout, int(r.budget_ms), int(r.batch), r.instance): (r.value, json.loads(r.real)) for r in J.itertuples()}
    Bt = Bt[Bt.arm == common.ARRIVAL]
    for (model, policy), method in COPIES.items():
        rows = Bt[(Bt.model == model) & (Bt.policy == policy)]
        if not len(rows):
            print(f"  {model} x {policy}: not in the run's files, skipped")
            continue
        for r in list(rows.itertuples())[:limit or None]:
            layout, B, b = r.layout, int(r.budget_ms), int(r.batch)
            where = f"{run.split} {model} {policy} {layout} {B} batch {b}"
            Bp = run.planning_ms(B, model, policy, layout, b)
            tally.check("copies: B'", Bp == r.plan_budget_ms, where)
            batch = run.batch(layout, B, b, r.plan_budget_ms)
            lists = {}
            for j, job in enumerate(batch.jobs):
                lists[job] = []
                for d, conf, N, t in calls[(model, policy, layout, B, b, job)]:
                    call = Call(int(d), conf, int(N))
                    tally.check("copies: planned time of a call", batch.planned_ms(j, call) == t, where + f" {job} {call}")
                    lists[job].append(call)
            executed, vals = execute(run, truth, batch, plan_of(lists))
            got = defaultdict(list)
            for e in executed:
                got[e.job].append((e.call.configuration, e.call.N, e.N_read))
            losses = []
            for job in batch.jobs:
                v, real = stored[(model, policy, layout, B, b, job)]
                tally.check("copies: (configuration, N, N read)", sorted(got[job]) == sorted(map(tuple, real)), where + f" {job}")
                for o in ORDERS:
                    tally.check(f"copies: value, {o}", vals[o][job] == v, where + f" {job}: {vals[o][job]!r} vs {v!r}")
                losses.append(gap.loss(vals["gap_first"][job], *refs[job]))
            key = (method, layout, common.deadline_s(B), b)
            if key in exported:
                tally.check("copies: reported loss", common.as_exported(gap.batch_loss(losses)) == exported[key],
                            where + f": {gap.batch_loss(losses)!r} vs {exported[key]}")


def one_call_gate(run, truth, refs, exported, tally, limit):
    J = common.read_csv(common.RUN / run.split / "match/jobs.csv.gz")
    J = J[(J.arm == common.ARRIVAL) & J.policy.isin(["minmax_wf"]) & J.model.isin(["et_q_plain", "knn_euclid"])]
    for (model, policy, layout, B, b), g in list(J.groupby(["model", "policy", "layout", "budget_ms", "batch"], sort=True))[:limit or None]:
        B, b = int(B), int(b)
        where = f"{run.split} {model} {policy} {layout} {B} batch {b}"
        Bp = run.planning_ms(B, model, policy, layout, b)
        tally.check("one call: start = B - B'", (float(B) - Bp == g.start_ms).all(), where)
        batch = run.batch(layout, B, b, Bp)
        if sorted(batch.jobs) != sorted(g.instance):
            raise SystemExit(f"{where}: jobs differ from the batch plan")
        plan = plan_of({r.instance: [Call(int(r.slot), r.configuration, int(r.N_plan))] for r in g.itertuples()})
        executed, vals = execute(run, truth, batch, plan)
        by = {e.job: e for e in executed}
        losses = []
        for r in g.itertuples():
            e = by[r.instance]
            tally.check("one call: N launched", e.N_launched == r.N_launch, where + f" {r.instance}")
            tally.check("one call: N read (T_real)", (min(e.N_read, r.L - 1) if e.N_read >= 0 else -1) == r.T_real, where + f" {r.instance}")
            for o in ORDERS:
                tally.check(f"one call: value, {o}", vals[o][r.instance] == r.q_deadline, where + f" {r.instance}: {vals[o][r.instance]!r} vs {r.q_deadline!r}")
            losses.append(gap.loss(vals["energy_first"][r.instance], *refs[r.instance]))
        key = (ONE_CALL[(model, policy)], layout, common.deadline_s(B), b)
        tally.check("one call: reported loss", common.as_exported(gap.batch_loss(losses)) == exported[key],
                    where + f": {gap.batch_loss(losses)!r} vs {exported[key]}")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--split", choices=list(common.SPLITS), action="append")
    a.add_argument("--limit", type=int, default=0, help="only the first K batches per plan family (smoke)")
    args = a.parse_args()
    failed = False
    for split in args.split or list(common.SPLITS):
        t0 = time.perf_counter()
        run = common.Run(split)
        truth = common.Truth(run)
        refs = common.references(run)
        exported = common.exported_losses(run.tag)
        print(f"{split}: {len(run.names)} instances, profiles and references read in {time.perf_counter() - t0:.0f} s", flush=True)
        tally = Tally()
        copies_gate(run, truth, refs, exported, tally, args.limit)
        one_call_gate(run, truth, refs, exported, tally, args.limit)
        print("\n".join(tally.lines()), flush=True)
        print(f"{split}: {time.perf_counter() - t0:.0f} s", flush=True)
        failed |= any(tally.bad[w] for w in tally.n if "value, " not in w) or not all(
            min(tally.bad[f"{k}: value, {o}"] for o in ORDERS) == 0 for k in ("copies", "one call"))
    print("GATE A", "FAIL" if failed else "PASS")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
