"""Gate of the objectives study (design note 24), validation, exact against data/results/studies/objectives.

    GATE_WORKERS=4 .venv/bin/python tests/gates/gate_objectives.py [--limit K] [--variant stored|measured] [--out DIR] [--stored-only]

stored    nothing planned: batches.csv and summary.txt of the three stored runs from their jobs and plans, the drawn sample, the
          100-batch run as a part of the full one, the medians of the measured planning times, the charges, the paper's table
planned   every row on every batch: B', the plan's scores, moves and whether it is row 1's plan; each job's value and number of
          calls; the batch losses and summary.txt from them
          variant stored = every row charged the chosen policy's decision time; measured = its own measured planning time

--limit K plans K batches per workload, layout and deadline, spread over the batch numbers: it confirms no mean, interval or line of
summary.txt from our own plans. The search times (search_ms) are measurements and are not compared; summary.txt's come from the
stored ones. Planned batches are kept in --out, one file per variant, workload, layout and deadline, under a fingerprint of the
code and inputs (the profiles and models are not in it); a rerun plans only the missing ones."""
import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(REPO)]
import common  # noqa: E402

from experiments.paper.objectives import setup as study  # noqa: E402
from experiments.paper.objectives import summary  # noqa: E402
from qubo_portfolio import gap, paths  # noqa: E402
from qubo_portfolio.data import batches, portfolio  # noqa: E402
from qubo_portfolio.data.feature_times import feature_ms  # noqa: E402
from qubo_portfolio.evaluation import double_load as dl  # noqa: E402
from qubo_portfolio.execution import simulate  # noqa: E402
from qubo_portfolio.scheduling.local_search import job_state  # noqa: E402
from qubo_portfolio.scheduling.objectives import measures  # noqa: E402
from qubo_portfolio.scheduling.problem import Batch  # noqa: E402
from qubo_portfolio.scheduling.sequencing import LaunchOrder  # noqa: E402
from qubo_portfolio.scheduling.waterfill import WaterFilling, all_pairs, lower_each_device  # noqa: E402

STORED = paths.STUDIES / "objectives"
CHARGE = paths.EVIDENCE / "larger_batches/decision_time/charge.csv"
OUT = paths.REPO / "workflow/logs/gate_objectives"
FULL = {"stored": "validation", "measured": "validation_measured_times"}
FACTORS, LAYOUTS, SAMPLE, SEED, CHUNK = (1, dl.FACTOR), dl.LAYOUTS, 100, 20261218, 4
CELL = ["factor", "layout", "budget_ms", "batch"]
PLAN = ["plan_budget_ms", "score", "emax", "max_mean", "moves", "transfers", "tie_moves", "same_as_1"]
# paper, tab:objectives: one call and several at D jobs, one and several at 2D; the mean over the five deadlines
PAPER = {(1, "7 B one"): "0.170", (1, "6 B several"): "0.136", (2, "7 B one"): "0.362", (2, "6 B several"): "0.327",
         (1, "5 A one"): "0.170", (1, "4 A several"): "0.124", (2, "5 A one"): "0.366", (2, "4 A several"): "0.317",
         (1, "3 A several plain"): "0.142", (2, "3 A several plain"): "0.392", (1, "2 E[max] one"): "0.168",
         (1, "1 E[max] several"): "0.120", (2, "2 E[max] one"): "0.366", (2, "1 E[max] several"): "0.305"}
G = {}


class Checks:
    def __init__(self):
        self.n, self.bad, self.first = Counter(), Counter(), {}

    def __call__(self, what, mine, stored, where=""):
        self.n[what] += 1
        if mine != stored:
            self.bad[what] += 1
            self.first.setdefault(what, f"{where}: {mine!r} vs {stored!r}")

    def lines(self, what, mine, stored):
        for i in range(max(len(mine), len(stored))):
            a, b = (x[i].rstrip() if i < len(x) else None for x in (mine, stored))
            self(what, a, b, f"line {i + 1}")

    def show(self):
        for w in self.n:
            print(f"  {w:66s} {self.n[w] - self.bad[w]:>7d} / {self.n[w]:<7d}"
                  + (f"  FIRST DIFFERENCE: {self.first[w]}" if self.bad[w] else ""), flush=True)
        return bool(sum(self.bad.values()))


# ---------------------------------------------------------------- the stored files

def shifts():
    """{variant: {(row, layout, factor): ms added to the devices' time}}. The run read these tables with pandas' fast parser."""
    op = pd.read_csv(paths.RUN / "overhead_plan.csv").set_index(["layout", "model", "policy"]).solve_ms
    ch = pd.read_csv(CHARGE).set_index(["layout", "factor", "what"]).solve_ms
    own = pd.read_csv(STORED / "planning_times/charge.csv").set_index(["row", "layout", "factor"]).median_ms
    cells = [(x, f) for x in LAYOUTS for f in FACTORS]
    free = {(n, x, f): float(op[x, "et_q_plain", "cp_Et"] if f == 1 else ch[x, f, "et_q_plain|cp_Et"])
            for n, r in study.ROWS.items() if not r.charged for x, f in cells}
    measured = {(n, x, f): -float(own[n, x, f] - own[study.CHOSEN, x, f]) for n, r in study.ROWS.items() if r.charged for x, f in cells}
    return {"stored": free, "measured": measured}


def variant_rows(variant):
    return [n for n, r in study.ROWS.items() if r.charged or variant == "stored"]


def tables(folder):
    return (common.read_csv(STORED / folder / "jobs.csv.gz"), common.read_csv(STORED / folder / "plans.csv.gz"),
            json.loads((STORED / folder / "manifest.json").read_text()))


def summary_lines(folder):
    x = (STORED / folder / "summary.txt").read_text().rstrip("\n").split("\n")
    assert x[-1].endswith(" s") and all(v.startswith("check: row 1 equals") for v in x[:2])
    return x[:2], x[2:-2]   # the last: an empty line and the run's seconds


def with_loss(J, refs):
    r = np.array([refs[n] for n in J.instance])
    return J.assign(loss=gap.loss(J.value, r[:, 0], r[:, 1]))


def derived(check, what, folder, J, Q, rows, charge):
    """batches.csv and summary.txt of a stored run from job and plan rows."""
    W, want = summary.losses(J, rows), common.read_csv(STORED / folder / "batches.csv").set_index(CELL)
    check(f"{what}: {folder}/batches.csv, rows and columns", (list(W.index), list(W)), (list(want.index), list(want)))
    if W.shape == want.shape:
        for a, b in zip(W.to_numpy().ravel(), want.to_numpy().ravel()):
            check(f"{what}: {folder}/batches.csv, losses", a, b)
    check.lines(f"{what}: {folder}/summary.txt, lines", summary.text(W, J, Q, charge), summary_lines(folder)[1])
    return W


def stored_part(check, refs):
    keep = {}
    for folder, variant in (("validation", "stored"), ("validation_sample", "stored"), ("validation_measured_times", "measured")):
        J, Q, m = tables(folder)
        keep[folder] = J, Q
        W = derived(check, "stored", folder, with_loss(J, refs), Q, variant_rows(variant), m["charge"])
        for (n, x, f), ms in G["shift"][variant].items():
            check("stored: ms added to the devices' time = manifest", ms, m["shift_ms"][f"{n}|{x}|{f}"], f"{folder} {n} {x} {f}")
        for f in FACTORS:
            for x in LAYOUTS:
                numbers = np.arange(len(G["batches"][f, x]))
                if folder == "validation_sample" and len(numbers) > SAMPLE:
                    numbers = np.sort(np.random.default_rng([SEED, f, LAYOUTS.index(x)]).choice(len(numbers), SAMPLE, replace=False))
                check("stored: batches drawn = manifest", numbers.tolist(), m["batches"][f"{f}|{x}"], f"{folder} {f} {x}")
        if folder == "validation":
            T = W.groupby(["factor", "layout", "budget_ms"]).mean().groupby(["factor", "budget_ms"]).mean()
            for (f, n), v in PAPER.items():
                check("stored: tab:objectives, digits", f"{T.loc[f][n].mean():.3f}", v, f"{f} {n}")
            for n, v in (("6 B several", "0.691"), (study.CHOSEN, "0.707")):
                check("stored: the text's 0.5 s means at twice the jobs", f"{T.loc[2, 500][n]:.3f}", v, n)
    for t, columns, extra in ((0, ["value", "calls"], ["instance"]), (1, PLAN, [])):
        key = ["row", *CELL, *extra]
        full = keep["validation"][t].set_index(key)[columns]
        part = keep["validation_sample"][t].set_index(key)[columns]
        for a, b in zip(full.loc[part.index].itertuples(), part.itertuples()):
            check(f"stored: the 100-batch run's {'plans' if t else 'jobs'} = the full run's", tuple(a), tuple(b))
    raw = pd.read_csv(STORED / "planning_times/raw.csv").groupby(["row", "layout", "factor"], sort=False).ms.median()
    want = common.read_csv(STORED / "planning_times/charge.csv")
    for (k, v), r in zip(raw.items(), want.itertuples(index=False)):
        check("stored: planning_times/charge.csv = the medians of raw.csv", (*k, v), tuple(r))


# ---------------------------------------------------------------- planning

def devices_time(f, layout, B, b, names):
    """B' of the chosen policy: at D jobs the run's, at 2D from the decision time measured at that size."""
    if f == 1:
        return G["run"].planning_ms(B, "et_q_plain", "cp_Et", layout, b)
    return B - (G["decision"][dl.LOCAL_SEARCH, layout] + float(np.max([G["feature_ms"][n] for n in names])))


def shared(rule, built):
    """The state rule, building a job's state once per B' (the original did the same): every plan starts by setting its calls."""
    def state(batch, j, profiles, reference=all_pairs):
        key = rule, batch.planning_ms, j
        if key not in built:
            built[key] = rule(batch, j, profiles, reference)
        return built[key]
    return state


def play_chunk(task):
    """{batch: {row: plan columns, value and calls per job, plan_s}} of a few batches."""
    variant, f, layout, B, numbers = task
    run, truth, prediction, out = G["run"], G["truth"], G["pred"], {}
    for b in numbers:
        t_batch = time.perf_counter()
        names = G["batches"][f, layout][b]
        rows = [run.position[n] for n in names]
        at = Batch(tuple(names), run.layouts[layout], tuple(run.configurations), portfolio.accepts(layout), run.F_hat[rows], run.s_hat[rows],
                   run.margins, run.granularity, run.v0[rows], float(B), float(devices_time(f, layout, B, b, names)))
        start = WaterFilling(all_pairs, (lower_each_device,)).plan(at, prediction).plan
        built, first, out[b] = {}, None, {}
        for n in variant_rows(variant):
            batch = replace(at, planning_ms=at.planning_ms + G["shift"][variant].get((n, layout, f), 0.0))
            t0 = time.perf_counter()
            planner = study.planner(study.ROWS[n], start)
            planner.state = shared(planner.state, built)
            p = planner.plan(batch, prediction)
            seconds = time.perf_counter() - t0
            taken = p.counts["order"]
            assert isinstance(taken, dict)
            order = [taken[j] for j in names]
            timed = [[(c, batch.planned_ms(q, c)) for c in own] for q, own in enumerate(order)]
            first = timed if n == study.CHOSEN else first
            emax, mean = measures([shared(job_state, built)(batch, q, prediction.possible_profiles(j)) for q, j in enumerate(names)], order)
            done = simulate.run(LaunchOrder().schedule(p.plan, batch), batch, run.measured(batch))
            values = simulate.values(done, batch, truth.reader(batch, "gap_first"))
            c = p.counts
            out[b][n] = dict(plan=[batch.planning_ms, p.value, emax, mean, c["moves"], c["transfers"], c["settled"], timed == first],
                             value=[float(values[j]) for j in names], calls=[len(o) for o in order], plan_s=seconds)
        out[b]["batch_s"] = time.perf_counter() - t_batch
    return out


def fingerprint():
    h, src = hashlib.sha256(), paths.REPO / "src/qubo_portfolio"
    files = [p for d in ("scheduling", "execution", "prediction") for p in sorted((src / d).rglob("*.py"))]
    files += [src / p for p in ("gap.py", "data/profiles.py", "data/portfolio.py", "data/batches.py", "data/feature_times.py", "evaluation/double_load.py")]
    files += [REPO / "experiments/paper/objectives/setup.py", Path(__file__), paths.DATASETS / "double_batches.json", paths.PORTFOLIO, CHARGE,
              paths.RUN / "overhead_plan.csv", STORED / "planning_times/charge.csv"]
    for p in files:
        h.update(p.read_bytes())
    h.update(f"{np.__version__} {pd.__version__}".encode())
    return h.hexdigest()[:16]


def play(variant, deadlines, limit, out):
    """{(factor, layout, deadline, batch): {row: outcome}}, planning what --out does not hold."""
    code, results, t0, fresh = fingerprint(), {}, time.perf_counter(), 0
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(common.WORKERS, mp_context=get_context("fork")) as ex:
        for f in FACTORS:
            for x in LAYOUTS:
                n = len(G["batches"][f, x])
                numbers = list(range(n)) if not limit else sorted({int(i) for i in np.linspace(0, n - 1, limit)})
                for B in deadlines:
                    file = out / f"{variant}_{f}_{x}_{B}.json"
                    old = json.loads(file.read_text()) if file.exists() else {}
                    done = {int(b): r for b, r in old["results"].items()} if old.get("code") == code else {}
                    todo = [b for b in numbers if b not in done]
                    for r in ex.map(play_chunk, [(variant, f, x, B, todo[a:a + CHUNK]) for a in range(0, len(todo), CHUNK)]):
                        done.update(r)
                    if todo:
                        part = file.with_suffix(".part")
                        part.write_text(json.dumps(dict(code=code, results={b: done[b] for b in sorted(done)})))
                        part.replace(file)
                    fresh += len(todo)
                    results.update({(f, x, B, b): done[b] for b in numbers})
    wall = time.perf_counter() - t0
    print(f"  {variant}: {fresh} batches planned, {len(results) - fresh} kept, {wall:.0f} s with {common.WORKERS} workers", flush=True)
    took = {k: {"batch_s": by.pop("batch_s")} for k, by in results.items()}
    T = pd.DataFrame([(n, f"{f}x {x}", 1e3 * o["plan_s"]) for (f, x, _, _), by in results.items() for n, o in by.items()], columns=pd.Index(["row", "layout", "ms"]))
    print("  mean ms per plan (rows with the same devices' time share the jobs' states; the first pays for them)\n" + T.groupby(["row", "layout"], sort=False).ms.mean().unstack().round(1).to_string())
    every = sum(len(b) for b in G["batches"].values()) * len(deadlines)
    cell = pd.Series({k: np.mean([by["batch_s"] for (f, x, _, _), by in took.items() if (f, x) == k]) for k in G["batches"]}) if took else None
    if cell is not None and len(results) < every:
        total = sum(cell[k] * len(b) * len(deadlines) for k, b in G["batches"].items())
        print(f"  every batch ({every}) at these means: {total / 60:.0f} worker-minutes", flush=True)
    return results


def planned_part(check, variant, deadlines, limit, out, refs):
    J, Q, m = tables(FULL[variant])
    results = play(variant, deadlines, limit, out)
    plans = {(r.row, r.factor, r.layout, int(r.budget_ms), int(r.batch)): r for r in Q.itertuples()}
    jobs = {k: g for k, g in J.groupby(["row", *CELL], sort=False)}
    mine_j, mine_q = [], []
    for (f, x, B, b), by in results.items():
        for n, o in by.items():
            key, where = (n, f, x, B, b), f"{variant} {n} {f}x {x} {B} batch {b}"
            r, g = plans[key], jobs[key]
            for c, v in zip(PLAN, o["plan"]):
                check(f"{variant}, planned: {c}", v, getattr(r, c), where)
            names = G["batches"][f, x][b]
            check(f"{variant}, planned: the batch's jobs", tuple(names), tuple(g.instance), where)
            for i, v, c, w, k in zip(names, o["value"], o["calls"], g.value, g.calls):
                check(f"{variant}, planned: a job's value", v, w, f"{where} {i}")
                check(f"{variant}, planned: a job's number of calls", c, k, f"{where} {i}")
                mine_j.append((*key, i, v, c))
            mine_q.append((*key, *o["plan"], r.search_ms))
    if not limit:
        check(f"{variant}, planned: plans of the stored run", len(mine_q), len(Q))
        ours = with_loss(pd.DataFrame(mine_j, columns=pd.Index(["row", *CELL, "instance", "value", "calls"])), refs)
        derived(check, f"{variant}, planned", FULL[variant], ours, pd.DataFrame(mine_q, columns=pd.Index(["row", *CELL, *PLAN, "search_ms"])),
                variant_rows(variant), m["charge"])


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--limit", type=int, default=0)
    a.add_argument("--variant", choices=list(FULL), action="append")
    a.add_argument("--out", type=Path, default=OUT)
    a.add_argument("--stored-only", action="store_true")
    args = a.parse_args()
    t0, check = time.perf_counter(), Checks()
    run = common.Run("validation")
    size = {x: len(run.layouts[x]) for x in LAYOUTS}
    G.update(run=run, shift=shifts(), decision=dl.decision_ms(pd.read_csv(CHARGE)), feature_ms=dict(zip(run.names, feature_ms(run.names))),
             batches={(f, x): [run.batches[k] for k in sorted(k for k in run.batches if k[0] == size[x])] if f == 1
                      else batches.stored("double_batches", "validation", f * size[x]) for f in FACTORS for x in LAYOUTS})
    refs = common.references(run)
    stored_part(check, refs)
    print(f"stored files read again in {time.perf_counter() - t0:.0f} s", flush=True)
    if not args.stored_only:
        G.update(truth=common.Truth(run), pred=common.predictions(run, ("et_q_plain",))["et_q_plain"])
        print(f"inputs read, {time.perf_counter() - t0:.0f} s", flush=True)
        deadlines = sorted(int(B) for B in common.read_csv(STORED / "validation/batches.csv").budget_ms.unique())
        for variant in args.variant or list(FULL):
            planned_part(check, variant, deadlines, args.limit, args.out, refs)
    failed = check.show()
    if args.limit or args.stored_only:
        print("A SAMPLE: the means, intervals and summary lines are not confirmed from our own plans")
    print(f"GATE OBJECTIVES {'FAIL' if failed else 'PASS'}  ({time.perf_counter() - t0:.0f} s)")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
