"""Gate of the study with twice as many jobs as devices (design note 22), exact against the stored study.

    GATE_WORKERS=4 .venv/bin/python tests/gates/gate_double_load.py [--split validation|test] [--limit K] [--out DIR]
                                                                    [--stored-only] [--no-tuning]

stored    nothing planned: losses from the stored values, batches.csv, choice.csv from the stored train_means.csv, every number of
          summary.txt (intervals included), results/numbers/more_jobs_*, the paper's tab:load, the reserved times
tuning    the static portfolio's mean losses on the 2x training batches = train_means.csv, and the recipes chosen from them
planned   the six methods on every 2x batch: each job's value and number of calls, each batch's loss, and summary.txt from them
check     the parent's own check: 180 of the run's batches (one job per device) = evidence/main_table

--limit K plans K batches per layout and deadline, spread over the batch numbers, and times the tuning on K training batches: it
confirms no training mean, no chosen recipe (it uses the stored ones) and no interval from our own plans.
Planned batches are kept in --out, one file per part, layout and deadline, under a fingerprint of the code and inputs (the profiles
and models are not in it); a rerun plans only the missing ones."""
import argparse
import gzip
import hashlib
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from qubo_portfolio import gap, paths  # noqa: E402
from qubo_portfolio.data import batches, portfolio  # noqa: E402
from qubo_portfolio.evaluation import double_load as dl  # noqa: E402
from qubo_portfolio.fitting import static_portfolio as st  # noqa: E402
from qubo_portfolio.evaluation.export import SPLIT_TAG  # noqa: E402
from qubo_portfolio.evaluation.statistics.bootstrap_as_run import MORE_JOBS_CHECK  # noqa: E402
from qubo_portfolio.scheduling.baselines.modos import Modos  # noqa: E402
from qubo_portfolio.scheduling.local_search import LocalSearch  # noqa: E402
from qubo_portfolio.scheduling.problem import Batch  # noqa: E402
from qubo_portfolio.scheduling.waterfill import WaterFilling  # noqa: E402

STORED = paths.DOUBLE_LOAD
OUT = paths.REPO / "workflow/logs/gate_double_load"
NAMES = dl.NAMES
METHOD = {row: m for m, row in NAMES.items()}
KEY = ["layout", "budget_ms", "batch"]
MODELS = {"forest": "et_q_plain", "training_mean": "best_single"}
CHUNK = 4
# scheduling_paper/v2/tables/load_rows.tex: per deadline static D, 2D, water-filling D, 2D, local search D, 2D
PAPER_LOAD = {500: "0.783 3.387 0.341 0.793 0.315 0.886", 1000: "0.370 1.212 0.251 0.514 0.202 0.450",
              2000: "0.254 0.619 0.188 0.378 0.145 0.357", 3000: "0.208 0.517 0.162 0.319 0.122 0.263",
              5000: "0.163 0.398 0.134 0.253 0.091 0.205"}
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


def stored_jobs(split):
    J = common.read_csv(STORED / split / "jobs.csv.gz")
    return J.assign(method=J.row.map(METHOD), deadline_ms=J.budget_ms)


def summary_parts(split):
    """summary.txt: the recipes, the check line, the statistics (the last line, its seconds, dropped)."""
    x = (STORED / split / "summary.txt").read_text().rstrip("\n").split("\n")
    i = next(k for k, line in enumerate(x) if line.startswith("check: "))
    assert x[i + 1] == "" and x[-1].endswith(" s")
    return x[:i], x[i], x[i + 2:-1]


def pivot(choice):
    return choice.pivot(index="budget_ms", columns="layout", values="recipe").to_string().split("\n")


def check_draws(split, deadlines):
    """The parent's 15 check samples {(layout, deadline): batch numbers} and its generator as they leave it."""
    rng, plan = np.random.default_rng(0), pd.read_csv(paths.RUN / "batch_plan.csv")
    count = plan.loc[plan.split == SPLIT_TAG[split]].groupby("k").batch.nunique()
    sizes = {x: int(count[len(portfolio.layouts()[x])]) for x in dl.LAYOUTS}
    return {(x, B): [int(i) for i in rng.choice(sizes[x], MORE_JOBS_CHECK // len(deadlines), replace=False)]
            for x in dl.LAYOUTS for B in deadlines}, rng


def main_table(split):
    W = common.read_csv(paths.EVIDENCE / "main_table" / split / "batches.csv").rename(columns=METHOD | {"budget_ms": "deadline_ms"})
    return W.set_index(["layout", "deadline_ms", "batch"]).sort_index()


def stored_part(check, split, refs, deadlines):
    J, tag = stored_jobs(split), SPLIT_TAG[split]
    r = np.array([refs[n] for n in J.instance])
    for a, b in zip(gap.loss(J.value, r[:, 0], r[:, 1]), J.loss):
        check("stored: a job's loss from its value", float(a), float(b))
    W, want = dl.losses(J), common.read_csv(STORED / split / "batches.csv").set_index(KEY)
    want = want.rename(columns=METHOD)[list(W.columns)]
    check("stored: batches of batches.csv", list(W.index), [tuple(i) for i in want.sort_index().index])
    for a, b in zip(W.to_numpy().ravel(), want.sort_index().to_numpy().ravel()):
        check("stored: batch losses of batches.csv", a, b)
    for (x, B, b), g in J.loc[J.method == dl.STATIC].groupby(KEY):
        check("stored: jobs of a batch = double_batches.json", tuple(g.instance), G["double"][split][x][b], f"{x} {B} {b}")
    recipes, _, statistics = summary_parts(split)
    choice = common.read_csv(STORED / split / "choice.csv")
    if split == "validation":
        what, source = "stored: recipes chosen from train_means.csv", st.choose(common.read_csv(STORED / "validation/train_means.csv"))
    else:   # the run read validation's file with pandas' fast parser, which changes last digits of the means, and wrote it again
        what, source = "stored: the recipes chosen on validation", pd.read_csv(STORED / "validation/choice.csv")
    for a, b in zip(source.itertuples(index=False), choice.itertuples(index=False)):
        check(what, tuple(a), tuple(b))
    check.lines("stored: summary.txt, recipes", pivot(choice), recipes)
    _, rng = check_draws(split, deadlines)
    check.lines("stored: summary.txt, statistics and intervals", dl.text(J, G["decision"], tag, rng).split("\n"), statistics)
    if split == "test":
        single, table = main_table(split), {}
        for clipped in (False, True):
            T = dl.load_table(single.clip(lower=0) if clipped else single, W.clip(lower=0) if clipped else W)
            table[clipped] = {B: " ".join(f"{v:.3f}" for v in T.loc[B]) for B in T.index}
        for B, row in PAPER_LOAD.items():
            for a, b in zip(table[False][B].split(), row.split()):
                check("stored: tab:load, digits", a, b, f"{B} ms")
        print(f"  tab:load with losses clipped at zero: {'the same digits' if table[True] == table[False] else 'other digits'}")
        ms = {m: G["decision"][m, dl.LAYOUTS[-1]] for m in (dl.LOCAL_SEARCH, dl.WATER_FILLING)}
        check("stored: reserved times, 223 and 157 ms", [round(x) for x in ms.values()], [223, 157])
        check("stored: their difference, 13 % of 0.5 s", round(100 * (ms[dl.LOCAL_SEARCH] - ms[dl.WATER_FILLING]) / 500), 13)


def exports(check):
    """results/numbers/more_jobs_* written again from both splits' stored jobs."""
    J = pd.concat([stored_jobs(s).assign(split=t) for s, t in SPLIT_TAG.items()])
    J["deadline_s"] = J.budget_ms / 1000
    B = J.groupby(["split", "method", "layout", "deadline_s", "batch"]).loss.max().reset_index()
    g, k = B.groupby(["split", "method", "deadline_s"]), ["split", "method", "deadline_s"]
    S = pd.DataFrame({"mean": B.groupby([*k, "layout"]).loss.mean().groupby(k).mean(), "median": g.loss.median(),
                      "p90": g.loss.quantile(.9), "batches": g.size()})
    jobs = J[["split", "method", "layout", "deadline_s", "batch", "instance", "loss", "calls"]].to_csv(index=False, float_format="%.8g")
    with gzip.open(paths.NUMBERS / "more_jobs_jobs.csv.gz", "rt") as f:
        check.lines("stored: numbers/more_jobs_jobs.csv.gz, lines", jobs.splitlines(), f.read().splitlines())
    for name, text in (("batches", B.to_csv(index=False, float_format="%.8g")), ("summary", S.to_csv(float_format="%.6g"))):
        check.lines(f"stored: numbers/more_jobs_{name}.csv, lines", text.splitlines(),
                    (paths.NUMBERS / f"more_jobs_{name}.csv").read_text().splitlines())


# ---------------------------------------------------------------- planning

def watched(planner, seen):
    """The planner, noting how many jobs its level search leaves without a call."""
    def noted(refine):
        def step(plan, level, batch, prediction):
            seen.append(len(level.idle))
            return refine(plan, level, batch, prediction)
        return step
    if isinstance(planner, Modos):
        return Modos(noted(planner.share))
    if isinstance(planner, WaterFilling):
        return WaterFilling(planner.reference, (noted(planner.refine[0]), *planner.refine[1:]), planner.pairs)
    if isinstance(planner, LocalSearch) and isinstance(planner.start, WaterFilling):
        return LocalSearch(watched(planner.start, seen), planner.objective, planner.transfer, planner.reference, planner.max_moves)
    return planner


def play_chunk(task):
    """{batch: {method: values, calls, plan_s, idle}} of a few batches."""
    part, layout, B, recipe, numbers = task
    run, truth, out = G["run"], G["truth"], {}
    decision = G["decision"] if part == "double" else G["decision_run"]
    for b in numbers:
        jobs = G["double"][run.split][layout][b] if part == "double" else run.batches[(len(run.layouts[layout]), b)]
        rows, out[b] = [run.position[n] for n in jobs], {}
        feature_ms = float(np.max(G["feature_ms"][rows]))
        for name, m in dl.methods(recipe, G["caps"]).items():
            seen = []
            batch = Batch(tuple(jobs), run.layouts[layout], tuple(run.configurations), portfolio.accepts(layout), run.F_hat[rows],
                          run.s_hat[rows], run.margins, run.granularity, run.v0[rows], float(B),
                          st.planning_ms(float(B), decision[name, layout], feature_ms))
            o = dl.play(dl.Method(watched(m.planner, seen), m.prediction, m.order), batch, G["pred"], run.measured(batch),
                        {x: truth.reader(batch, x) for x in ("gap_first", "energy_first")})
            out[b][name] = asdict(o) | {"idle": sum(seen)}
    return out


def tune_chunk(task):
    layout, B, members = task
    return G["tuning"].losses(layout, B, members)


def fingerprint():
    h, src = hashlib.sha256(), paths.REPO / "src/qubo_portfolio"
    files = [f for d in ("scheduling", "execution", "prediction") for f in sorted((src / d).rglob("*.py"))]
    files += [src / f for f in ("gap.py", "data/profiles.py", "data/portfolio.py", "data/batches.py", "data/feature_times.py",
                                "fitting/static_portfolio.py", "evaluation/double_load.py")]
    files += [paths.DATASETS / "double_batches.json", paths.DATASETS / "training_batches.json", paths.PORTFOLIO,
              STORED / "decision_time/charge.csv", paths.RUN / "overhead_plan.csv", STORED / "validation/choice.csv"]
    for f in files:
        h.update(f.read_bytes())
    h.update(f"{np.__version__} {pd.__version__}".encode())
    return h.hexdigest()[:16]


def kept(file, code):
    x = json.loads(file.read_text()) if file.exists() else {}
    return x["results"] if x.get("code") == code else {}


def keep(file, code, results):
    part = file.with_suffix(".part")
    part.write_text(json.dumps(dict(code=code, results=results)))
    part.replace(file)


def spread(n, k):
    return list(range(n)) if not k else sorted({int(i) for i in np.linspace(0, n - 1, k)})


def pool():
    return ProcessPoolExecutor(common.WORKERS, mp_context=get_context("fork"))


def play_cells(part, cells, recipe, out, code):
    """{(layout, deadline, batch): {method: outcome}} of the cells {(layout, deadline): batch numbers}."""
    results, t0, fresh = {}, time.perf_counter(), 0
    with pool() as ex:
        for (layout, B), numbers in cells.items():
            file = out / f"{part}_{G['run'].split}_{layout}_{B}.json"
            done = {int(b): r for b, r in kept(file, code).items()}
            todo = [b for b in numbers if b not in done]
            for r in ex.map(play_chunk, [(part, layout, B, recipe[layout, B], todo[a:a + CHUNK]) for a in range(0, len(todo), CHUNK)]):
                done.update(r)
            fresh += len(todo)
            if todo:
                keep(file, code, {b: done[b] for b in sorted(done)})
            results.update({(layout, B, b): done[b] for b in numbers})
    print(f"  {part}: {fresh} batches planned, {len(results) - fresh} kept, {time.perf_counter() - t0:.0f} s", flush=True)
    return results


def rows_of(results, refs):
    """Our job rows, as the stored jobs.csv.gz holds them."""
    run, out = G["run"], []
    for (layout, B, b), by in results.items():
        for m, o in by.items():
            for n, v, k in zip(G["double"][run.split][layout][b], o["values"], o["calls"]):
                out.append((m, layout, B, b, n, v, k, float(gap.loss(v, *refs[n]))))
    return pd.DataFrame(out, columns=pd.Index(["method", "layout", "deadline_ms", "batch", "instance", "value", "calls", "loss"]))


def timing(results, counts):
    """Time per plan and jobs left without a call by the level search, by layout; and what every 2x batch would take."""
    T = pd.DataFrame([(m, x, o["plan_s"], o["idle"], sum(k == 0 for k in o["calls"])) for (x, _, _), by in results.items() for m, o in by.items()],
                     columns=pd.Index(["method", "layout", "s", "idle", "no_call"]))
    g = T.groupby(["method", "layout"], sort=False).s
    print("  ms per plan (mean | largest):\n" + pd.DataFrame({x: (1e3 * g.agg(x)).round(1) for x in ("mean", "max")}).unstack("layout").to_string())
    per_batch = T.groupby("layout").s.sum() / T.loc[T.method == dl.STATIC].groupby("layout").size()
    total = sum(per_batch[x] * n for x, n in counts.items())
    print(f"  jobs idle in the level search: {int(T.idle.sum())}; jobs without a call in the plan: {int(T.no_call.sum())}")
    print(f"  planning every 2x batch of the split at these means: {total / 60:.1f} worker-minutes")


def tune(check, deadlines, limit, out, code):
    """The mean losses of every recipe on the 2x training batches, a cell at a time; returns the chosen recipes (full run)."""
    t0, means, n, wall, whole = time.perf_counter(), [], 0, 0.0, 0.0
    G["tuning"] = tuning = st.Tuning(st.load_run_jobs(common.WORKERS), {x: G["decision"][dl.STATIC, x] for x in dl.LAYOUTS})
    print(f"  tuning: training jobs read in {time.perf_counter() - t0:.0f} s", flush=True)
    every = 0
    with pool() as ex:
        for layout in dl.LAYOUTS:
            drawn = batches.stored("training_batches", "train", dl.FACTOR * len(tuning.layouts[layout]))
            every += len(drawn) * len(deadlines)
            members = [(b, drawn[b]) for b in spread(len(drawn), limit)]
            for B in deadlines:
                file = out / f"tuning_{layout}_{B}.json"
                done = {} if limit else kept(file, code)
                if not done:
                    t1 = time.perf_counter()
                    L = pd.concat(ex.map(tune_chunk, [(layout, B, dict(members[a:a + CHUNK])) for a in range(0, len(members), CHUNK)]), ignore_index=True)
                    wall += time.perf_counter() - t1
                    whole += (time.perf_counter() - t1) * common.WORKERS * len(drawn) / len(members)
                    n += len(members)
                    done = {"rows": [list(r) for r in st.mean_losses(L).itertuples(index=False, name=None)]}
                    if not limit:
                        keep(file, code, done)
                means += done["rows"]
    print(f"  tuning: {n} training batches in {wall:.0f} s with {common.WORKERS} workers; at this rate all {every}: "
          f"{whole / 60:.1f} worker-minutes", flush=True)
    if limit:
        return None
    means = pd.DataFrame(means, columns=pd.Index(["layout", "budget_ms", "recipe", "loss"]))
    chosen = st.choose(means)
    for what, mine in (("train_means.csv", means), ("choice.csv", chosen)):
        stored = common.read_csv(STORED / "validation" / what)
        check(f"tuning: {what}, rows", len(mine), len(stored))
        for a, b in zip(mine.itertuples(index=False), stored.itertuples(index=False)):
            check(f"tuning: {what}, layout, deadline, recipe, mean loss", tuple(a), tuple(b))
    return chosen


def planned_part(check, split, refs, chosen, deadlines, limit, out, code):
    J = stored_jobs(split)
    recipe = {(r.layout, int(r.budget_ms)): r.recipe for r in chosen.itertuples()}
    double = G["double"][split]
    counts = {x: len(double[x]) * len(deadlines) for x in dl.LAYOUTS}
    results = play_cells("double", {(x, B): spread(len(double[x]), limit) for x in dl.LAYOUTS for B in deadlines}, recipe, out, code)
    timing(results, counts)
    mine = rows_of(results, refs)
    want = {(r.method, r.layout, int(r.budget_ms), int(r.batch), r.instance): (r.value, int(r.calls)) for r in J.itertuples()}
    for m, x, B, b, n, value, calls, _ in mine.itertuples(index=False, name=None):
        k = (m, x, B, b, n)
        check(f"planned: {m}, value", value, want[k][0], str(k))
        check(f"planned: {m}, number of calls", calls, want[k][1], str(k))
    W = common.read_csv(STORED / split / "batches.csv").set_index(KEY).rename(columns=METHOD)
    ours = dl.losses(mine)
    for m in ours:
        for k, v in ours[m].items():
            check("planned: batch losses", v, W.at[k, m], f"{m} {k}")

    # the parent's check at one job per device
    draws, rng = check_draws(split, deadlines)
    old = common.read_csv(paths.BASELINES / "validation/choice.csv")
    results = play_cells("check", {c: b[:limit or None] for c, b in draws.items()},
                         {(r.layout, int(r.budget_ms)): r.recipe for r in old.itertuples()}, out, code)
    M, largest = main_table(split), dict.fromkeys(NAMES, 0.0)
    for (x, B, b), by in results.items():
        for m, o in by.items():
            names = G["run"].batches[(len(G["run"].layouts[x]), b)]
            loss = gap.batch_loss([gap.loss(v, *refs[n]) for n, v in zip(names, o["values"])])
            check("check: batch losses at one job per device = main_table", loss, M.at[(x, B, b), m], f"{m} {x} {B} {b}")
            largest[m] = max(largest[m], abs(loss - float(M.at[(x, B, b), m])))
    if not limit:
        recipes, line, statistics = summary_parts(split)
        check("planned: rows of jobs.csv.gz", len(mine), len(J))
        check.lines("planned: summary.txt, recipes", pivot(chosen), recipes)
        check.lines("planned: summary.txt, check line", [f"check: {len(results)} of the run's batches against the main table, largest difference "
                                                         f"per row: { {NAMES[m]: d for m, d in largest.items()} }"], [line])
        check.lines("planned: summary.txt, statistics and intervals", dl.text(mine, G["decision"], SPLIT_TAG[split], rng).split("\n"), statistics)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--split", choices=list(common.SPLITS), action="append")
    a.add_argument("--limit", type=int, default=0)
    a.add_argument("--out", type=Path, default=OUT)
    a.add_argument("--stored-only", action="store_true")
    a.add_argument("--no-tuning", action="store_true", help="use the stored recipes")
    args = a.parse_args()
    t0, deadlines, code = time.perf_counter(), [int(b) for b in common.protocol()["budgets_ms"] if b >= 500], fingerprint()
    sizes = {x: dl.FACTOR * len(portfolio.layouts()[x]) for x in dl.LAYOUTS}
    G.update(decision=dl.decision_ms(common.read_csv(STORED / "decision_time/charge.csv")),
             decision_run=dl.decision_ms_of_run(common.read_csv(paths.RUN / "overhead_plan.csv")),
             double={s: {x: batches.stored("double_batches", s, k) for x, k in sizes.items()} for s in common.SPLITS})
    failed, check = False, Checks()
    exports(check)
    chosen = common.read_csv(STORED / "validation/choice.csv")
    if not args.stored_only:
        args.out.mkdir(parents=True, exist_ok=True)
        if not args.no_tuning:
            mine = tune(check, deadlines, args.limit, args.out, code)
            chosen = chosen if mine is None else mine
            G["caps"] = G.pop("tuning").caps
    failed |= check.show()
    for split in args.split or list(common.SPLITS):
        t1, check = time.perf_counter(), Checks()
        print(split, flush=True)
        run = common.Run(split)
        refs = common.references(run)
        stored_part(check, split, refs, deadlines)
        if not args.stored_only:
            if "caps" not in G:
                training = common.performance.TrainingProfiles.load(common.performance.load_train(), workers=common.WORKERS)
                G["caps"] = st.caps(training, run.profile_set)
            pred = common.predictions(run, tuple(MODELS.values()))
            G.update(run=run, truth=common.Truth(run), pred={k: pred[m] for k, m in MODELS.items()},
                     feature_ms=st.feature_times.feature_ms(run.names))
            print(f"  inputs read in {time.perf_counter() - t1:.0f} s", flush=True)
            planned_part(check, split, refs, chosen, deadlines, args.limit, args.out, code)
        failed |= check.show()
        print(f"{split}: {time.perf_counter() - t1:.0f} s", flush=True)
    scope = "stored results only" if args.stored_only else f"sample, {args.limit} per cell" if args.limit else "full"
    print(f"{time.perf_counter() - t0:.0f} s\nGATE DOUBLE LOAD ({scope})", "FAIL" if failed else "PASS")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
