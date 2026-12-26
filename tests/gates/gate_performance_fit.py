"""Gate of the trained performance predictors against the paper's: a fit and a tuning made by this repository, exact.

    .venv/bin/python tests/gates/gate_performance_fit.py FIT TUNING [FEATURES]

FIT (fitting/performance/fit.py): training instances, standardiser, kNN, every tree and training leaf of the forest = the stored
models; the weights of every validation and test instance = the stored models' weights.
TUNING (fitting/performance/tuning.py): the settings of every trial, its regret at every deadline and the choice = the run's
(performance_models/build/tuning).
FEATURES: the features folder they were made from, if not the stored one: the trained models then read it, the stored models the stored
features."""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from qubo_portfolio import paths  # noqa: E402
from qubo_portfolio.data import datasets  # noqa: E402
from qubo_portfolio.evaluation.results.validation import DEADLINES  # noqa: E402
from qubo_portfolio.prediction import performance as pf  # noqa: E402

STORED = paths.BUILD_CONFIG.parent / "tuning"
failed = False


def check(what: str, same: int, of: int) -> None:
    global failed
    failed |= same != of or not of
    print(f"  {what:58s} {same:>7d} / {of:<7d}" + ("" if same == of else "  DIFFERENT"))


def models(folder: Path, computed: Path | None) -> None:
    print("the trained models")
    files = sorted(f.name for f in paths.PERFORMANCE_MODELS.iterdir())
    check("files, byte for byte", sum((folder / f).read_bytes() == (paths.PERFORMANCE_MODELS / f).read_bytes() for f in files), len(files))
    check("training instances, in order", int(pf.load_train(folder) == pf.load_train()), 1)
    new, old = pf.load_standardiser(folder), pf.load_standardiser()
    check("standardiser: columns", sum(a == b for a, b in zip(new.columns, old.columns, strict=True)), len(old.columns))
    for part in ("mean", "std"):
        check(f"standardiser: {part}", int((getattr(new, part) == getattr(old, part)).sum()), len(old.columns))
    knn, stored_knn = pf.NearestNeighbours.load(folder), pf.NearestNeighbours.load()
    check("kNN: training features", int((knn.train_features == stored_knn.train_features).sum()), stored_knn.train_features.size)
    check("kNN: k", int(knn.k == stored_knn.k), 1)
    forest, stored = pf.Forest.load(folder), pf.Forest.load()
    trees = len(stored.offsets) - 1
    check("forest: number of trees", len(forest.offsets) - 1, trees)
    check("forest: trees with every split equal", sum(all(np.array_equal(a, b) for a, b in zip(forest.tree(t), stored.tree(t))) for t in range(trees)), trees)
    check("forest: trees with every training leaf equal", int((forest.train_leaves == stored.train_leaves).all(axis=1).sum()), trees)
    check("forest: in-bag counts", int((forest.counts == stored.counts).sum()), stored.counts.size)
    master = datasets.instances()
    for split, tag in common.SPLITS.items():
        names = [str(x) for x in np.load(paths.PROCESSED / f"planner_inputs/weights_{tag}.npz")["names"]]
        pools = [master[n]["pool"] for n in names]
        ours, theirs = (pf.quality_features(names, pools, features=f) for f in (computed, None))
        for what, a, b in (("forest", forest, stored), ("kNN", knn, stored_knn)):
            check(f"{split}: instances with the {what}'s weights equal", int((a.weights(new(ours)) == b.weights(old(theirs))).all(axis=1).sum()), len(names))


def tuning(folder: Path) -> None:
    print("the tuning")
    chosen = json.loads((folder / "settings.json").read_text())
    selected = json.loads((STORED / "selection.json").read_text())["models"]
    for name, stored_name, settings in (("forest", "et_q_plain", {"trees": "n_estimators", "leaf_size": "min_samples_leaf"}), ("knn", "knn_euclid", {"k": "k"})):
        new, old = common.read_csv(folder / f"{name}.csv"), common.read_csv(STORED / stored_name / "trials.csv")
        check(f"{name}: number of trials", len(new), len(old))
        for ours, theirs in settings.items():
            check(f"{name}: {ours} of every trial", int((new[ours] == old[theirs]).sum()), len(old))
        for B in DEADLINES:
            check(f"{name}: regret at {B / 1000:g} s", int((new[f"regret_{B}"] == old[f"quality_regret@{B}"]).sum()), len(old))
        best = selected[stored_name]["selected"]
        check(f"{name}: chosen settings", sum(chosen[ours] == best["values"][theirs] for ours, theirs in settings.items()), len(settings))
        check(f"{name}: mean rank of the chosen", int(new.mean_rank.min() == best["score"]), 1)


if __name__ == "__main__":
    models(Path(sys.argv[1]), Path(sys.argv[3]) if len(sys.argv) > 3 else None)
    tuning(Path(sys.argv[2]))
    print("GATE PERFORMANCE FIT", "FAIL" if failed else "PASS")
    sys.exit(failed)
