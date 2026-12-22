"""Gates 1-3 of Part 3 (design note 7): timing prediction from the converted models against the run's stored files, exact.

    .venv/bin/python tests/gates/gate_timing.py [--split validation|test]

1 estimates  prediction.timing.run_predict on the split's instances (in the run's order) = estimates/estimates.csv, arm lgbm_huber,
             F_hat_ms and s_hat_ms of every instance x configuration, after the CSV round trip the run made (%.17g)
2 margins    prediction.timing.load_margins = protocol.json waterfill.margins, every configuration, both targets
3 B'         DecisionTimes.planning_ms = every stored B': copies_batches.csv plan_budget_ms (arm lgbm_huber_arrival, every model and
             policy), and B - B' = start_ms of every one-call job of jobs.csv.gz (arm lgbm_huber_arrival; every
             model and policy but the clairvoyant oracle_timing_model, which pays no decision time)
"""
import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from qubo_portfolio.data import datasets, portfolio  # noqa: E402
from qubo_portfolio.prediction import timing  # noqa: E402
from qubo_portfolio.prediction.decision_time import DecisionTimes  # noqa: E402


def round_trip(x):
    return np.array([float("%.17g" % v) for v in np.ravel(x)]).reshape(np.shape(x))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--split", choices=list(common.SPLITS), action="append")
    args = a.parse_args()
    models = timing.load_models()
    confs = list(portfolio.configurations())
    proto = common.protocol()
    n, bad, first = Counter(), Counter(), {}

    def check(what, ok, where):
        n[what] += 1
        if not ok:
            bad[what] += 1
            first.setdefault(what, where)

    mine = timing.margin_table(timing.load_margins(), confs)
    for c, conf in enumerate(confs):
        check("2 margins (configuration x target)", tuple(map(float, mine[c])) == tuple(proto["waterfill"]["margins"][conf]),
              f"{conf}: {tuple(mine[c])} vs {proto['waterfill']['margins'][conf]}")
    master = datasets.instances()
    dt = DecisionTimes(common.RUN)
    for split in args.split or list(common.SPLITS):
        t0 = time.perf_counter()
        tag = common.SPLITS[split]
        names = (common.RUN / split / "instances.txt").read_text().split()
        pools = [master[x]["pool"] for x in names]
        F_hat, s_hat = timing.run_predict(models, confs, names, pools)
        F_hat, s_hat = round_trip(F_hat), round_trip(s_hat)
        est = common.read_csv(common.RUN / split / "estimates/estimates.csv")
        est = est[est.arm == "lgbm_huber"].set_index(["instance", "configuration"])
        for i, x in enumerate(names):
            for c, conf in enumerate(confs):
                r = est.loc[(x, conf)]
                check(f"1 estimates F_hat ({split})", F_hat[i, c] == r.F_hat_ms, f"{x} {conf}: {F_hat[i, c]!r} vs {r.F_hat_ms!r}")
                check(f"1 estimates s_hat ({split})", s_hat[i, c] == r.s_hat_ms, f"{x} {conf}: {s_hat[i, c]!r} vs {r.s_hat_ms!r}")
        layouts = portfolio.layouts()
        cb = common.read_csv(common.RUN / split / "match/copies_batches.csv")
        for r in cb[cb.arm == common.ARRIVAL].itertuples():
            Bp = dt.planning_ms(r.budget_ms, r.layout, r.model, r.policy, tag, len(layouts[r.layout]), int(r.batch))
            check(f"3 B' of a copies plan ({split})", Bp == r.plan_budget_ms, f"{r.model} {r.policy} {r.layout} {r.budget_ms} {r.batch}")
        J = common.read_csv(common.RUN / split / "match/jobs.csv.gz", usecols=["arm", "model", "policy", "layout", "budget_ms", "batch", "start_ms"])
        J = J[(J.arm == common.ARRIVAL) & ~J.model.str.startswith("oracle")]   # the clairvoyant rows plan at B
        for (m, p, l, B, b), g in J.groupby(["model", "policy", "layout", "budget_ms", "batch"]):
            Bp = dt.planning_ms(B, l, m, p, tag, len(layouts[l]), int(b))
            for s in g.start_ms:
                check(f"3 B - B' = start of a one-call job ({split})", float(B) - Bp == s, f"{m} {p} {l} {B} {b}")
        print(f"{split}: {time.perf_counter() - t0:.0f} s", flush=True)
    for w in n:
        print(f"  {w:52s} {n[w] - bad[w]:>8d} / {n[w]:<8d}" + (f"  FIRST DIFFERENCE: {first[w]}" if bad[w] else ""))
    failed = any(bad.values())
    print("GATE TIMING", "FAIL" if failed else "PASS")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
