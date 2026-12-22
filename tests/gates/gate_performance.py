"""Gates 4 and 5 of Part 3 (design note 7): performance prediction from the converted models, exact, every validation and test
instance.

    .venv/bin/python tests/gates/gate_performance.py [--split validation|test]

4 weights   Forest top 15 (renormalised) and NearestNeighbours (k = 7) = data/processed/planner_inputs/weights_{valid,test}.npz,
            whole matrices; the uncapped forest weights = the parent's quantile_neighbourhood.weights on the stored artefact
5 profiles  against what the parent's code built for the run (the reference side, read through the parent's own modules: the
            run's KnotCurves of pipeline.curve_predict, and explore's neighbour tails and references on the planner inputs):
            curves     per job x profile set the knots and their rounded values, the end, the value at every N up to the end,
                       and best at 0, 1, end / 3, end, end + 5 (WeightedMeanValue; check labels keep the old names)
            possible   per job the neighbours and their weights; per configuration the end, the 11 lowest at the candidate
                       lengths up to the end, and the best single call at 0, 1, end / 3, end, end + 5
The parent is imported for the reference side only.
"""
import argparse
import json
import sys
import time
import types
from collections import Counter
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PARENT = REPO.parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

from qubo_portfolio import paths  # noqa: E402
from qubo_portfolio.data import datasets, portfolio  # noqa: E402
from qubo_portfolio.prediction import performance as pf  # noqa: E402
from qubo_portfolio.scheduling.local_search import lengths  # noqa: E402

MODELS = ("et_q_plain", "knn_euclid")


class Reference:
    """The parent's predictions of the run: its curves (pipeline.curve_predict on the build's artefact) and its planner inputs
    (explore with weights_{split}.npz and cache.joblib), as the run's match and copies stages built them."""

    def __init__(self, split, model):
        sys.path[:0] = [str(PARENT / p) for p in ("", "experiments/matching_report", "experiments/quality_models",
                                                   "experiments/copies_explore", "experiments/budget_sized")]
        sys.modules.setdefault("dimod", types.ModuleType("dimod"))
        import joblib
        import pipeline as pl
        import qdata
        self.pl = pl
        out = PARENT / "experiments/matching_report/results/report_20261216" / common.SPLITS[split]
        pl.use_run(out)
        self.names = pl.eval_names(out)
        root, cfg = pl.build()
        art = joblib.load(root / f"models/{model}/artifact.joblib")
        self.cv, self.algo = pl.curve_predict(art, qdata.features(cfg), self.names), dict(art["configurations"])
        from performance_predict.trace import quantile_neighbourhood as qn
        self.W = qn.weights(art["weighting"], qn.standardise(qdata.features(cfg).loc[self.names], art["standardiser"]))
        import explore as ex
        proto = common.protocol()
        cd = PARENT / proto["copies"]["calib"]
        ex.TOP = int(json.loads((cd / "manifest.json").read_text()).get("top", ex.TOP))
        wz = np.load(cd / f"weights_{common.SPLITS[split]}.npz")
        row = {n: r for r, n in enumerate(wz["names"])}
        cache = joblib.load(cd / "cache.joblib")
        confs = list(cfg["configurations"])
        ex._P.update(train=list(wz["train"]), valid=self.names, tails=cache["tails"], q01=cache["q01"], confs=confs)
        ex._P.setdefault("W", {})[model] = wz[f"W_{model}"][[row[n] for n in self.names]]
        self.ex, self.model, self.conf_index = ex, model, {c: i for i, c in enumerate(confs)}

    def neighbours(self, q):
        w = self.ex._P["W"][self.model][q]
        nz = np.flatnonzero(w > 0)
        return [self.ex._P["train"][r] for r in nz], w[nz] / w[nz].sum()

    def end(self, nb, configuration):
        al = self.pl.CONFIGS[configuration][0]
        return max(self.ex._P["tails"][r][al]["L"] for r in nb) - 1

    def lowest(self, nb, configuration, Ns):
        return self.ex.neighbour_tails(nb, self.pl.CONFIGS[configuration][0], np.asarray(Ns))

    def best_single(self, nb, configuration, n):
        return self.ex.reference(nb, np.eye(len(nb)), {self.conf_index[configuration]: int(n)})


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
    t0 = time.perf_counter()
    training = pf.TrainingProfiles.load(train)
    profile_set = {c: s for c, (s, _) in portfolio.configurations().items()}
    sets = sorted(set(profile_set.values()))
    forest, knn = pf.Forest(), pf.NearestNeighbours()
    print(f"training profiles read in {time.perf_counter() - t0:.0f} s", flush=True)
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
        for model in MODELS:
            ref = Reference(split, model)
            if model == "et_q_plain":
                order = [names.index(v) for v in ref.names]
                same = (W[model][order] == ref.W).all(1)
                for q in np.flatnonzero(~same):
                    check(f"4 forest uncapped = parent's weights ({split})", False, ref.names[q])
                n[f"4 forest uncapped = parent's weights ({split})"] += int(same.sum())
            pred = pf.predict(forest if model == "et_q_plain" else knn, st(pf.quality_features(ref.names, [master[v]["pool"] for v in ref.names])),
                              ref.names, training, profile_set, pf.FOREST_TOP if model == "et_q_plain" else None)
            for q, job in enumerate(ref.names):
                where = f"{split} {model} {job}"
                for s in sets:
                    algo = ref.algo[next(c for c in profile_set if profile_set[c] == s)]
                    U, V = ref.cv.knots((q, algo))
                    c = pred.value_of_set(job, s)
                    check("5 curve knots and values", np.array_equal(U, c.U) and np.array_equal(V, c.V), f"{where} {s}")
                    end = ref.cv.last((q, algo))
                    check("5 curve end", end == c.end, f"{where} {s}")
                    check("5 curve at every N", np.array_equal(ref.cv.head((q, algo), end), c.values(end)), f"{where} {s}")
                    for m_ in (0, 1, end // 3, end, end + 5):
                        check("5 curve best_upto", ref.cv.upto((q, algo), m_) == c.best(m_), f"{where} {s} {m_}")
                nb, wr = ref.neighbours(q)
                pp = pred.possible_profiles(job)
                check("5 possible profiles: neighbours, weights", [train[r] for r in pp.rows] == nb and np.array_equal(pp.weights, wr), where)
                for conf in profile_set:
                    end = ref.end(nb, conf)
                    check("5 possible profiles: end", end == pp.end(conf), f"{where} {conf}")
                    Ns = lengths(end)
                    check("5 possible profiles: 11 lowest", np.array_equal(ref.lowest(nb, conf, Ns), pp.lowest(conf, Ns)), f"{where} {conf}")
                    for m_ in (0, 1, end // 3, end, end + 5):
                        check("5 possible profiles: best single call", np.array_equal(ref.best_single(nb, conf, m_), pp.best_single(conf, m_)),
                              f"{where} {conf} {m_}")
            print(f"{split} {model}: {time.perf_counter() - t0:.0f} s", flush=True)
    for w in n:
        print(f"  {w:52s} {n[w] - bad[w]:>8d} / {n[w]:<8d}" + (f"  FIRST DIFFERENCE: {first[w]}" if bad[w] else ""))
    failed = any(bad.values())
    print("GATE PERFORMANCE", "FAIL" if failed else "PASS")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
