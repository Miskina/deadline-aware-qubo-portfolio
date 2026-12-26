"""Gate of the generated instances: those made again from settings and seeds against the paper's, exact.

    .venv/bin/python tests/gates/gate_instances.py FOLDER

FOLDER (python -m qubo_portfolio.instances.generate): every cell of the settings table = the stored text, column by column; Q (values,
columns, rows) and h of every file, read again, have the hash of the stored settings table, and their shapes and types are right. Where the
stored matrices are in data/ (the part instances_generated, not needed otherwise), they are compared directly too."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from qubo_portfolio import paths
from qubo_portfolio.data import datasets, instances

INSTANCES = 2129
failed = False


def check(what: str, same: int, of: int) -> None:
    global failed
    failed |= same != of or not of
    print(f"  {what:58s} {same:>7d} / {of:<7d}" + ("" if same == of and of else "  DIFFERENT"))


def settings(folder: Path) -> list[str]:
    print("the settings table")
    stored = pd.read_csv(paths.GENERATED_GENERATOR, dtype=str, keep_default_na=False).set_index("instance_id")
    new = pd.read_csv(folder / paths.GENERATED_GENERATOR.relative_to(paths.INSTANCES), dtype=str, keep_default_na=False).set_index("instance_id")
    names = [n for n, r in datasets.instances().items() if r["pool"] == "generated"]
    check("instances of the data set", len(names), INSTANCES)
    check("instances in the table, in order", int(new.index.equals(stored.index)) * len(new), len(names))
    check("columns", sum(a == b for a, b in zip(new.columns, stored.columns)), max(len(new.columns), len(stored.columns)))
    new = new.reindex(index=stored.index, columns=stored.columns)
    for c in stored.columns:
        check(c, int((new[c] == stored[c]).sum()), len(names))
    return names


TYPES = {"Q_data": np.float64, "Q_indices": np.int64, "Q_indptr": np.int64, "Q_shape": np.int64, "h": np.float64}


def archived(names: list[str]) -> bool:
    """Whether the stored matrices are here to compare with."""
    return all((paths.GENERATED_INSTANCES / f"{n}.npz").exists() for n in names)


def coefficients(folder: Path, names: list[str]) -> None:
    print("the coefficients")
    files, stored = folder / paths.GENERATED_INSTANCES.relative_to(paths.INSTANCES), paths.GENERATED_INSTANCES
    check("files", sum((files / f"{n}.npz").exists() for n in names), max(len(names), len(list(files.iterdir()))))
    table = pd.read_csv(paths.GENERATED_GENERATOR, dtype={"content_sha256": str}).set_index("instance_id")
    direct = archived(names)
    same = dict.fromkeys(("shapes and types", "Q and h have the stored hash", *["Q and h = the stored matrices"] * direct), 0)
    for name in names:
        if not (files / f"{name}.npz").exists():
            continue
        new, n = np.load(files / f"{name}.npz"), int(table.n_nodes[name])
        same["shapes and types"] += (all(new[k].dtype == t for k, t in TYPES.items()) and new["Q_shape"].tolist() == [n, n]
                                     and new["Q_indptr"].shape == (n + 1,) and new["h"].shape == (n,) and new["Q_data"].shape == new["Q_indices"].shape)
        same["Q and h have the stored hash"] += instances.content_sha256(*instances.matrix("generated", name, generated=files)) == table.content_sha256[name]
        if direct:
            old = np.load(stored / f"{name}.npz")
            same["Q and h = the stored matrices"] += all(new[k].dtype == old[k].dtype and np.array_equal(new[k], old[k]) for k in TYPES)
    for what, k in same.items():
        check(what, k, len(names))
    if not direct:
        print("  the stored matrices are not in data/: compared by hash only")


if __name__ == "__main__":
    coefficients(Path(sys.argv[1]), settings(Path(sys.argv[1])))
    print("GATE INSTANCES", "FAIL" if failed else "PASS")
    sys.exit(failed)
