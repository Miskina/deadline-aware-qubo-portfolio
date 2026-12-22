"""Gate of the selection (design note 20, §2): the run's selection/{cells.csv, ranks.csv, selection.json} on validation, exact.

    .venv/bin/python tests/gates/gate_selection.py

The batch losses come from the run's stored job values (evaluation.results.run.read_run) with the references of gap.py.
"""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from qubo_portfolio import paths  # noqa: E402
from qubo_portfolio.data import datasets  # noqa: E402
from qubo_portfolio.evaluation import export  # noqa: E402
from qubo_portfolio.evaluation.results import run as results_run  # noqa: E402
from qubo_portfolio.fitting import selection  # noqa: E402

PAIRS = (*results_run.REPRODUCED, ("best_single", "minmax_wf"))


def main():
    t0 = time.perf_counter()
    names = (common.RUN / "validation/instances.txt").read_text().split()
    master = datasets.instances()
    refs = common.references(SimpleNamespace(names=names, pool={n: master[n]["pool"] for n in names}))
    batches, _, _ = results_run.read_run("validation", refs, PAIRS)
    s = selection.select(batches)
    pair = {export.run_policy(*p).id: p for p in PAIRS}
    failed = False

    def check(what, mine, stored):
        nonlocal failed
        same = sum(x == y for x, y in zip(mine, stored))
        ok = len(mine) == len(stored) == same and len(stored) > 0
        failed |= not ok
        print(f"  {what:44s} {same:>5d} / {len(stored):<5d}" + ("" if ok else f"  FIRST DIFFERENCE: {next(((x, y) for x, y in zip(mine, stored) if x != y), 'lengths')}"))

    C = common.read_csv(paths.SELECTION / "cells.csv")
    mine = {(r["layout"], r["deadline_ms"], *pair[r["policy"]]): (r["mean"], r["size"], r["rank"]) for r in s.cells.to_dict("records")}
    stored = {(r["layout"], r["budget_ms"], r["model"], r["policy"]): (r["mean"], r["size"], r["rank"]) for r in C.to_dict("records")}
    for k, what in enumerate(("cells: mean loss", "cells: batches", "cells: rank")):
        check(what, [(key, mine[key][k] if key in mine else None) for key in stored], [(key, v[k]) for key, v in stored.items()])
    failed |= set(mine) != set(stored)
    rows = [(*pair[r["policy"]], r["mean_rank"], r["cells_first"], r["mean_loss"]) for r in s.ranks.to_dict("records")]
    fields = ("model", "policy", "mean_rank", "cells_first", "mean_loss")
    check("ranks.csv: rows in order", rows, [tuple(r[f] for f in fields) for r in common.read_csv(paths.SELECTION / "ranks.csv").to_dict("records")])
    J = json.loads((paths.SELECTION / "selection.json").read_text())
    check("selection.json: ranks in order", rows, [tuple(r[f] for f in fields) for r in J["ranks"]])
    check("selection.json: the chosen pair", [pair[s.chosen]], [(J["chosen"], J["chosen_policy"])])
    check("selection.json: candidates", sorted(pair[c] for c in selection.CANDIDATES), sorted(map(tuple, J["candidates"])))
    check("selection.json: number of cells", [len(s.cells[selection.CELL].drop_duplicates())], [J["cells"]])
    print(f"{time.perf_counter() - t0:.0f} s\nGATE SELECTION", "FAIL" if failed else "PASS")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
