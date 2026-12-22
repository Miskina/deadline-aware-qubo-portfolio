"""Gate of the reachable-best reference (design note 20, §1).

    .venv/bin/python tests/gates/gate_reference.py [--split validation|test] [--limit K]

  reference  every row of match/copies_jobs.csv.gz: `reference` = evaluation.reference.reachable_best at the full deadline and the
             measured times, exact
  Figure 11  (test) every line of Figure_11_single_call_winners.csv as written, from the exported references (numbers/instances.csv)
             as the paper's script did; the same counts with the references of gap.py are printed beside it
"""
import argparse
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from qubo_portfolio import gap, paths  # noqa: E402
from qubo_portfolio.data import portfolio, profiles  # noqa: E402
from qubo_portfolio.evaluation import reference  # noqa: E402
from qubo_portfolio.scheduling.problem import RANK  # noqa: E402

DEADLINES = (500, 1000, 2000, 3000, 5000)
CATEGORIES = ("tabu", "SA", "bSB", "dSB", reference.SEVERAL, reference.ALL)
POOL = {"mqlib": "Max-Cut", "generated": "generated"}
_W = {}


def instance_task(name):
    run = _W["run"]
    pool, i = run.pool[name], run.position[name]
    sets = [run.profile_set[c] for c in run.configurations]
    by_set = {s: profiles.load(pool, s, name, lowest=RANK) for s in dict.fromkeys(sets)}
    v = reference.reachable_values(by_set, sets, gap.bound(pool, name), run.F[i], run.s[i], DEADLINES)
    best = {l: reference.reachable_best(v, np.asarray(portfolio.accepts(l).any(axis=1)), run.v0[i]) for l in run.layouts}
    return name, best, reference.best_by_algorithm(v, [c.split("/")[0] for c in run.configurations])


def figure_lines(run, by_algorithm, refs):
    """The lines of Figure 11's CSV after its header."""
    n, total = Counter(), Counter(run.pool.values())
    for name, best in by_algorithm.items():
        for k, B in enumerate(DEADLINES):
            n[run.pool[name], B, reference.winner({a: float(gap.loss(v[k], *refs[name])) for a, v in best.items()})] += 1
    return [f"{POOL[p]},{B / 1000:g},{c},{n[p, B, c]},{100 * n[p, B, c] / total[p]:.4f}" for p in ("mqlib", "generated") for B in DEADLINES for c in CATEGORIES]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--split", choices=list(common.SPLITS), action="append")
    a.add_argument("--limit", type=int, default=0, help="only the first K instances (smoke; no figure)")
    args = a.parse_args()
    failed = False
    for split in args.split or list(common.SPLITS):
        t0 = time.perf_counter()
        run = _W["run"] = common.Run(split)
        names = run.names[:args.limit] if args.limit else run.names
        with ProcessPoolExecutor(common.WORKERS, mp_context=get_context("fork")) as ex:
            got = list(ex.map(instance_task, names, chunksize=4))
        best = {n: b for n, b, _ in got}
        J = common.read_csv(common.RUN / split / "match/copies_jobs.csv.gz", usecols=["layout", "budget_ms", "instance", "reference", "value", "regret"])
        J = J[J.instance.isin(best)]
        mine = np.array([best[n][l][DEADLINES.index(B)] for n, l, B in zip(J.instance, J.layout, J.budget_ms)])
        ok, reg = mine == J.reference.to_numpy(), J.value.to_numpy() - mine == J.regret.to_numpy()
        print(f"{split}: {len(names)} instances, {time.perf_counter() - t0:.0f} s")
        for what, x in (("reference of a job", ok), ("regret = value - reference", reg)):
            print(f"  {what:44s} {int(x.sum()):>7d} / {len(x):<7d}" + ("" if x.all() else f"  FIRST DIFFERENCE: {J[~x].iloc[0].to_dict()} vs {mine[~x][0]!r}"))
        failed |= not (ok.all() and reg.all() and len(J))
        if split == "test" and not args.limit:
            I = common.read_csv(paths.NUMBERS / "instances.csv").set_index("instance")
            alg = {n: v for n, _, v in got}
            stored = (paths.PAPER_FIGURES / "Figure_11_single_call_winners.csv").read_text().splitlines()[1:]
            lines = figure_lines(run, alg, {n: (I.gap_best[n], I.gap_random[n]) for n in names})
            full = figure_lines(run, alg, common.references(run))
            same = sum(x == y for x, y in zip(lines, stored))
            print(f"  {'Figure 11, lines as written':44s} {same:>7d} / {len(stored):<7d}" + "".join(f"\n    {x} vs {y}" for x, y in zip(lines, stored) if x != y))
            print(f"  (with full-precision references: {sum(x == y for x, y in zip(full, stored))} of {len(stored)} lines the same)")
            failed |= lines != stored
    print("GATE REFERENCE", "FAIL" if failed else "PASS")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
