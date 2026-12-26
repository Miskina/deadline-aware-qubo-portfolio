"""Gate of the reachable-best reference.

    .venv/bin/python tests/gates/gate_reference.py [--split validation|test] [--limit K]

  reference  every row of match/copies_jobs.csv.gz: `reference` = evaluation.reference.reachable_best at the full deadline and the
             measured times, exact
  Figure 11  (test) every line of Figure_11_single_call_winners.csv as written, from the exported references (numbers/instances.csv)
             as the paper's script did; the same counts with the references of gap.py are printed beside it
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from qubo_portfolio import paths  # noqa: E402
from qubo_portfolio.evaluation.paper import reachable  # noqa: E402
from qubo_portfolio.evaluation.paper.style import DEADLINES  # noqa: E402


def figure_lines(run, found, refs):
    """The lines of Figure 11's CSV after its header."""
    x = reachable.winners(found, run.pool, refs)
    return [f"{p},{s:g},{c},{n},{share:.4f}" for p, s, c, n, share in x.itertuples(index=False)]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--split", choices=list(common.SPLITS), action="append")
    a.add_argument("--limit", type=int, default=0, help="only the first K instances (smoke; no figure)")
    args = a.parse_args()
    failed = False
    for split in args.split or list(common.SPLITS):
        t0 = time.perf_counter()
        run = common.Run(split)
        names = run.names[:args.limit] if args.limit else run.names
        found = reachable.reachable(run, common.WORKERS, names)
        J = common.read_csv(common.RUN / split / "match/copies_jobs.csv.gz", usecols=["layout", "budget_ms", "instance", "reference", "value", "regret"])
        J = J[J.instance.isin(names)]
        mine = np.array([found.best[n, l][DEADLINES.index(B)] for n, l, B in zip(J.instance, J.layout, J.budget_ms)])
        ok, reg = mine == J.reference.to_numpy(), J.value.to_numpy() - mine == J.regret.to_numpy()
        print(f"{split}: {len(names)} instances, {time.perf_counter() - t0:.0f} s")
        for what, x in (("reference of a job", ok), ("regret = value - reference", reg)):
            print(f"  {what:44s} {int(x.sum()):>7d} / {len(x):<7d}" + ("" if x.all() else f"  FIRST DIFFERENCE: {J[~x].iloc[0].to_dict()} vs {mine[~x][0]!r}"))
        failed |= not (ok.all() and reg.all() and len(J))
        if split == "test" and not args.limit:
            I = common.read_csv(paths.NUMBERS / "instances.csv").set_index("instance")
            stored = (paths.PAPER_FIGURES / "Figure_11_single_call_winners.csv").read_text().splitlines()[1:]
            lines = figure_lines(run, found, {n: (I.gap_best[n], I.gap_random[n]) for n in names})
            full = figure_lines(run, found, common.references(run))
            same = sum(x == y for x, y in zip(lines, stored))
            print(f"  {'Figure 11, lines as written':44s} {same:>7d} / {len(stored):<7d}" + "".join(f"\n    {x} vs {y}" for x, y in zip(lines, stored) if x != y))
            print(f"  (with full-precision references: {sum(x == y for x, y in zip(full, stored))} of {len(stored)} lines the same)")
            failed |= lines != stored
    print("GATE REFERENCE", "FAIL" if failed else "PASS")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
