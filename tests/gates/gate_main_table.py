"""Gate of the main table and the 29-method export, both splits, exact.

    .venv/bin/python tests/gates/gate_main_table.py

From the full-precision job values (results.methods; the planners' gates show our plans give these values) and gap.py's references:
main table   batches.csv and table.csv of evidence/main_table (every float), and the printed table with its intervals
export       batches, jobs, calls, summary and instances of results/numbers: every line, at the export's precision
"""
import gzip
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from qubo_portfolio import paths  # noqa: E402
from qubo_portfolio.data import datasets, instances, layout, profiles  # noqa: E402
from qubo_portfolio.evaluation import export, main_table  # noqa: E402
from qubo_portfolio.evaluation.results import methods  # noqa: E402
from qubo_portfolio.evaluation.results.run import RUN_ID  # noqa: E402

SPLITS = ("validation", "test")
OK = True


def check(what, good, total):
    global OK
    OK &= good == total and total > 0
    print(f"  {what:66s} {good:>8d} / {total:<8d}", flush=True)


def lines(what, ours, stored):
    """Both files hold the same lines, whatever their order; then whether the order is the same too (information)."""
    a, b = Counter(ours), Counter(stored)
    check(f"{what}: lines", sum((a & b).values()), max(len(ours), len(stored)))
    if a != b:
        print("    ours only:", list((a - b))[:2], "\n    stored only:", list((b - a))[:2])
    elif ours != stored:
        print(f"    ({what}: the same lines in another order)")


def stored_lines(name):
    path = paths.NUMBERS / name
    return (gzip.open(path, "rt") if name.endswith(".gz") else open(path)).read().splitlines()


RUN_NAMES = {"SA": "sa", "bSB": "bsb", "dSB": "dsb", "dSB_FPGA": "dsb_fpga", "tabu": "tabu"}   # in the run's order: ties go to the first


def description(item):
    """n, the pairs with a nonzero coupling (None without the instance's file), and the algorithm holding the lowest energy."""
    pool, name = item
    here = (paths.DATA / layout.path("instance", pool, name)).exists()
    q, _, _, w = instances.coefficients(pool, name) if here else (None,) * 4
    low = {a: float(profiles.load(pool, own, name, lowest=1).runs.min()) for a, own in RUN_NAMES.items()}
    return name, len(q) if here else None, len(w) if here else None, min(low, key=low.__getitem__)


def file_counts():
    """{instance: m} of the Max-Cut graphs as their files state it: edges of weight zero included."""
    info = common.read_csv(paths.MQLIB_INFO, usecols=["fname", "m"])
    return dict(zip(info.fname.str.removesuffix(".zip"), info.m))


def main():
    t0 = time.perf_counter()
    master, inst = datasets.instances(), common.read_csv(paths.NUMBERS / "instances.csv", dtype=str)
    B, J, C, R = [], [], [], {}
    pool = ProcessPoolExecutor(common.WORKERS)   # reads the instances while the tables are built
    described = pool.map(description, [(master[n]["pool"], n) for n in inst.instance], chunksize=16)
    for split in SPLITS:
        names = (paths.RUN / split / "instances.txt").read_text().split()
        refs = common.references(SimpleNamespace(names=names, pool={n: master[n]["pool"] for n in names}))
        R.update(refs)
        b, j, _ = methods.read_methods(split, refs)
        B.append(b)
        J.append(j)
        C.append(export.calls(methods.read_calls(split), split))
        W = main_table.losses(b, RUN_ID)
        folder = paths.EVIDENCE / "main_table" / split
        want = common.read_csv(folder / "batches.csv").set_index(["layout", "budget_ms", "batch"]).sort_index()
        assert list(want.columns) == list(main_table.NAMES.values()) and list(want.index) == list(W.index)
        check(f"{split}: main table, batch losses", int((W.to_numpy() == want.to_numpy()).sum()), want.size)
        T, want = main_table.means(W), common.read_csv(folder / "table.csv").set_index("row")
        check(f"{split}: main table, means", int((T.to_numpy() == want.loc[list(main_table.NAMES.values())].to_numpy()).sum()), want.size)
        printed = (folder / ("summary.txt" if split == "validation" else "chain.log")).read_text().splitlines()
        start = max(i for i, x in enumerate(printed) if x == "mean reported loss, %")
        ours = [x.rstrip() for x in main_table.text(W).splitlines()]
        got = [x.rstrip() for x in printed[start:start + len(ours)]]
        check(f"{split}: main table, printed lines", sum(x == y for x, y in zip(ours, got)), len(ours))
        if split == "test":
            print("\n" + main_table.text(W) + "\n")
        for x, y in zip(ours, got):
            if x != y:
                print(f"    ours   {x}\n    stored {y}")
                break
    b, j = pd.concat(B, ignore_index=True), pd.concat(J, ignore_index=True)
    lines("export, batches.csv.gz", export.text(export.batches(b), "batches").splitlines(), stored_lines("batches.csv.gz"))
    lines("export, jobs.csv.gz", export.text(export.jobs(j), "jobs").splitlines(), stored_lines("jobs.csv.gz"))
    lines("export, calls.csv.gz", export.text(pd.concat(C), "calls").splitlines(), stored_lines("calls.csv.gz"))
    lines("export, summary.csv", export.text(export.summary(b), "summary").splitlines(), stored_lines("summary.csv"))
    d = {n: rest for n, *rest in described}
    pool.shutdown()
    stated = file_counts()
    m, absent = {n: stated.get(n, d[n][1]) for n in inst.instance}, {n for n in inst.instance if d[n][0] is None}
    print(f"  note: m counts couplings of weight zero in {sum(m[n] != d[n][1] for n in m if n not in absent)} Max-Cut instances")
    uncounted = {n for n in absent if m[n] is None}
    if absent:
        print(f"  NOT CHECKED: the number of variables of {len(absent)} instances whose files are not here (Max-Cut: scripts/download_mqlib.py; "
              f"generated: the part instances_generated of the data), and the number of couplings of {len(uncounted)} of them")
    unread = {"n": absent, "m": uncounted}
    fam = j.drop_duplicates("instance").set_index("instance").family
    for what, ours, stored in (("n", [str(d[n][0]) for n in inst.instance], inst.n), ("m", [str(m[n]) for n in inst.instance], inst.m),
                               ("best_found_by", [d[n][2] for n in inst.instance], inst.best_found_by),
                               ("family", [fam[n] for n in inst.instance], inst.family),
                               ("gap_best", [f"{R[n][0]:.10g}" for n in inst.instance], inst.gap_best),
                               ("gap_random", [f"{R[n][1]:.10g}" for n in inst.instance], inst.gap_random)):
        looked = [(n, x, y) for n, x, y in zip(inst.instance, ours, stored) if n not in unread.get(what, ())]
        if not looked and unread.get(what):
            continue   # none of the files is here: said above
        bad = [(n, x, y) for n, x, y in looked if x != y]
        check(f"export, instances.csv: {what}", len(looked) - len(bad), len(looked))
        if bad:
            print("    ", bad[:4])
    print(f"GATE MAIN TABLE {'PASS' if OK else 'FAIL'}  ({time.perf_counter() - t0:.0f} s)")
    return not OK


if __name__ == "__main__":
    sys.exit(main())
