"""Gate 4 of Part 3 (design note 7): the predictors' weights from the converted models, exact, every validation and test instance.

    .venv/bin/python tests/gates/gate_weights.py [--split validation|test]

Forest top 15 (renormalised) and NearestNeighbours (k = 7) = data/processed/planner_inputs/weights_{valid,test}.npz, whole matrices,
and the training instances' order. The predicted profiles are checked against the original code by migration/gates/performance_gate.py,
and through the plans by gates B and C.
"""
import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

from qubo_portfolio import paths  # noqa: E402
from qubo_portfolio.data import datasets  # noqa: E402
from qubo_portfolio.prediction import performance as pf  # noqa: E402


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--split", choices=list(common.SPLITS), action="append")
    args = a.parse_args()
    n, bad, first = Counter(), Counter(), {}

    def check(what, ok, where):
        n[what] += 1
        if not ok:
            bad[what] += 1
            first.setdefault(what, where)

    st, train = pf.load_standardiser(), pf.load_train()
    master = datasets.instances()
    forest, knn = pf.Forest(), pf.NearestNeighbours()
    for split in args.split or list(common.SPLITS):
        t0 = time.perf_counter()
        z = np.load(paths.PROCESSED / f"planner_inputs/weights_{common.SPLITS[split]}.npz")
        names = [str(x) for x in z["names"]]
        check("4 training order = stored", [str(x) for x in z["train"]] == train, split)
        x = st(pf.quality_features(names, [master[v]["pool"] for v in names]))
        W = {"et_q_plain": forest.weights(x), "knn_euclid": knn.weights(x)}
        for what, mine, stored in (("forest top 15", pf.top_k(W["et_q_plain"], pf.FOREST_TOP), z["W_et_q_plain"]),
                                   ("kNN 7", W["knn_euclid"], z["W_knn_euclid"])):
            for q in range(len(names)):
                check(f"4 {what} = stored, rows ({split})", np.array_equal(mine[q], stored[q]), f"{split} {names[q]}")
        print(f"{split}: {time.perf_counter() - t0:.0f} s", flush=True)
    for w in n:
        print(f"  {w:52s} {n[w] - bad[w]:>8d} / {n[w]:<8d}" + (f"  FIRST DIFFERENCE: {first[w]}" if bad[w] else ""))
    failed = any(bad.values())
    print("GATE WEIGHTS", "FAIL" if failed else "PASS")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
