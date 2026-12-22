"""Gate of the static time-shared portfolio and its tuning on training batches (design note 19), exact against the stored run.

    GATE_WORKERS=4 .venv/bin/python tests/gates/gate_static.py [--split validation|test] [--no-tuning] [--limit K]

  inputs   the training instances, their predicted timing (tables/timing.csv) and measured timing (the timing builds'
           datasets/*_train.csv, production rows); the feature times against the run's 1,431 features_max_ms; the evaluation
           batches and the 2x batches (datasets/double_batches.json) against the run's
  tuning   evidence/baselines/validation: train_means.csv (every row, in its order), choice.csv
  static   both splits, the recipes chosen here (with --no-tuning: the stored choice): calls.csv.gz (device, configuration, N,
           planned ms) and jobs.csv.gz (values); batch losses at %.8g = numbers/batches.csv.gz, method static_portfolio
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
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from qubo_portfolio import gap, paths  # noqa: E402
from qubo_portfolio.data import batches, datasets, feature_times  # noqa: E402
from qubo_portfolio.evaluation import static_tuning as st  # noqa: E402
from qubo_portfolio.execution import simulate  # noqa: E402
from qubo_portfolio.prediction.timing.fit import RUN_FITS  # noqa: E402
from qubo_portfolio.scheduling.baselines.static import Recipe, StaticPortfolio  # noqa: E402
from qubo_portfolio.scheduling.problem import calls  # noqa: E402
from qubo_portfolio.scheduling.sequencing import LaunchOrder  # noqa: E402

BUILD = paths.BUILD_CONFIG.parent
MACHINE = {"timing_m1": "m1", "timing_m2": "m2", "timing_fpga": "fpga"}
DOUBLE = {"cpu_gpu": 4, "cpu_gpu_strix": 6, "cpu_gpu_strix_fpga": 8}   # the layouts of the run's larger-batches study
CHUNK = 60
_W = {}


class Checks:
    def __init__(self):
        self.n, self.bad, self.first = Counter(), Counter(), {}

    def __call__(self, what, mine, stored, where=""):
        self.n[what] += 1
        if mine != stored:
            self.bad[what] += 1
            self.first.setdefault(what, f"{where}: {mine} vs {stored}")

    def arrays(self, what, mine, stored):
        same = np.asarray(mine) == np.asarray(stored)
        self.n[what] += same.size
        if not same.all():
            self.bad[what] += int((~same).sum())
            self.first.setdefault(what, f"first at {np.argwhere(~same)[0]}")

    def show(self):
        for w in self.n:
            print(f"  {w:64s} {self.n[w] - self.bad[w]:>7d} / {self.n[w]:<7d}"
                  + (f"  FIRST DIFFERENCE: {self.first[w]}" if self.bad[w] else ""), flush=True)


def check_inputs(check, jobs):
    names, confs = list(jobs.names), list(jobs.configurations)
    check("training instances = train_all.txt, in order", names, (BUILD / "datasets/train_all.txt").read_text().split())
    t = common.read_csv(BUILD / "tables/timing.csv").pivot(index="instance", columns="configuration").loc[names]
    check.arrays("predicted timing = tables/timing.csv", jobs.F_hat, t.F_hat_ms[confs].to_numpy())
    check.arrays("predicted timing = tables/timing.csv", jobs.s_hat, t.s_hat_ms[confs].to_numpy())
    for fit in RUN_FITS:
        stem = fit.measured_as.replace("/", "_").lower()
        d = common.read_csv(paths.PROCESSED / f"timing_models/{MACHINE[fit.description]}/build/datasets/{stem}_train.csv")
        d = d[d.production.astype(bool) & d.kind.isin(["mqlib", "native_set_a_n1000"])].set_index("instance").loc[names]
        c = confs.index(fit.configuration)
        check.arrays("measured timing = the timing builds' *_train.csv", jobs.F[:, c], d.F_ms.to_numpy())
        check.arrays("measured timing = the timing builds' *_train.csv", jobs.s[:, c], d.s_ms.to_numpy())
    plan = pd.read_csv(paths.RUN / "batch_plan.csv").sort_values(["split", "k", "batch", "position"])
    features = common.read_csv(paths.RUN / "batch_features.csv").set_index(["split", "k", "batch"]).features_max_ms
    of = dict(zip(plan.instance, feature_times.feature_ms(list(plan.instance))))
    split_of = {tag: split for split, tag in common.SPLITS.items()}
    for key, g in plan.groupby(["split", "k", "batch"]):
        assert isinstance(key, tuple)
        tag, k, b = key
        check("slowest feature extraction = batch_features.csv", max(of[n] for n in g.instance), features[key], str(key))
        check("batches drawn = batch_plan.csv", batches.draw(datasets.split("paper", split_of[tag]), k)[b], tuple(g.instance), str(key))
    for split in common.SPLITS:
        J = pd.read_csv(paths.EVIDENCE / f"larger_batches/{split}/jobs.csv.gz")
        J = J.loc[(J.row == "static portfolio") & (J.budget_ms == 500)]
        for layout, k in DOUBLE.items():
            run = [tuple(g.instance) for _, g in J.loc[J.layout == layout].groupby("batch")]
            mine = batches.stored("double_batches", split, k)
            check("2x batches: number of batches", len(mine), len(run), f"{split} {layout}")
            for b, (x, y) in enumerate(zip(mine, run)):
                check("2x batches = larger_batches/jobs.csv.gz", x, y, f"{split} {layout} {b}")


def tune_task(task):
    return _W["tuning"].losses(*task)


def tune(check, tuning, budgets, limit):
    """The mean loss table of every layout and deadline, in the run's order."""
    tasks = []
    for layout, types in tuning.layouts.items():
        members = list(enumerate(batches.stored("training_batches", "train", len(types))))[:limit or None]
        tasks += [(layout, B, dict(members[a:a + CHUNK])) for B in budgets for a in range(0, len(members), CHUNK)]
    _W["tuning"] = tuning
    t0 = time.perf_counter()
    with ProcessPoolExecutor(min(common.WORKERS, 4), mp_context=get_context("fork")) as ex:
        losses = pd.concat(ex.map(tune_task, tasks), ignore_index=True)
    print(f"  tuning: {len(losses)} (batch, recipe) losses in {time.perf_counter() - t0:.0f} s", flush=True)
    means = st.mean_losses(losses)
    chosen = st.choose(means)
    if not limit:
        for what, mine in (("train_means.csv", means), ("choice.csv", chosen)):
            stored = common.read_csv(paths.BASELINES / "validation" / what)
            check(f"{what}: number of rows", len(mine), len(stored))
            for x, y in zip(mine.itertuples(index=False), stored.itertuples(index=False)):
                check(f"{what}: layout, deadline, recipe, mean loss", tuple(x), tuple(y))
    return chosen


def evaluate(check, split, chosen, caps, timing_ms, limit):
    run = common.Run(split)
    truth, refs = common.Truth(run), common.references(run)
    exported = common.exported_losses(run.tag)
    key = ["layout", "budget_ms", "batch", "instance"]
    J, C = (common.read_csv(paths.BASELINES / split / f).query("policy == 'static'").set_index(key)
            for f in ("jobs.csv.gz", "calls.csv.gz"))
    values, stored_calls = J.value.to_dict(), C.calls.to_dict()
    seen = 0
    for layout, B, recipe in zip(chosen.layout, chosen.budget_ms, chosen.recipe):
        planner, k = StaticPortfolio(Recipe.parse(recipe), caps), len(run.layouts[layout])
        for b in sorted(b for (size, b) in run.batches if size == k):
            if limit and b >= limit:
                continue
            Bp = st.planning_ms(B, timing_ms[layout], run.decision.features[(run.tag, k, b)])
            batch = run.batch(layout, B, b, Bp)
            plan = planner.plan(batch).plan
            done = simulate.run(LaunchOrder().schedule(plan, batch), batch, run.measured(batch))
            got = simulate.values(done, batch, truth.reader(batch, "gap_first"))
            for j, n in enumerate(batch.jobs):
                where = f"{split} {layout} {B} {b} {n}"
                mine = [[c.device, c.configuration, c.N, batch.planned_ms(j, c)] for c in calls(plan, n)]
                check("static calls: device, configuration, N, planned ms", mine, json.loads(stored_calls[(layout, B, b, n)]), where)
                check("static values", got[n], values[(layout, B, b, n)], where)
                seen += 1
            loss = gap.batch_loss([gap.loss(got[n], *refs[n]) for n in batch.jobs])
            check("batch losses at %.8g = numbers/batches.csv.gz", common.as_exported(loss),
                  exported.get(("static_portfolio", layout, common.deadline_s(B), b)), f"{split} {layout} {B} {b}")
    if not limit:
        check("static rows of the split", seen, len(J), split)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--split", choices=list(common.SPLITS), action="append")
    a.add_argument("--no-tuning", action="store_true", help="evaluate the stored choice")
    a.add_argument("--limit", type=int, default=0, help="only batches below K, no tuning comparison (smoke)")
    args = a.parse_args()
    t0, budgets, timing_ms = time.perf_counter(), common.protocol()["budgets_ms"], st.timing_call_ms()
    jobs = st.load_run_jobs(min(common.WORKERS, 4))
    tuning = st.Tuning(jobs, timing_ms)
    check = Checks()
    print(f"training jobs read in {time.perf_counter() - t0:.0f} s", flush=True)
    check_inputs(check, jobs)
    chosen = common.read_csv(paths.BASELINES / "validation/choice.csv")
    if not args.no_tuning:
        mine = tune(check, tuning, budgets, args.limit)
        chosen = chosen if args.limit else mine
    check.show()
    failed = bool(sum(check.bad.values()))
    for split in args.split or list(common.SPLITS):
        t1, check = time.perf_counter(), Checks()
        evaluate(check, split, chosen, tuning.caps, timing_ms, args.limit)
        print(f"{split}: {time.perf_counter() - t1:.0f} s")
        check.show()
        failed |= bool(sum(check.bad.values()))
    print(f"{time.perf_counter() - t0:.0f} s\nGATE STATIC", "FAIL" if failed else "PASS")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
