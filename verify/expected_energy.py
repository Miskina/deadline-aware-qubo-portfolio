"""The energy of a uniformly random assignment, sum_i q_i / 2 + sum_{i<j} w_ij / 4, of every instance of the bounds tables, from its coefficients.

    .venv/bin/python verify/expected_energy.py --out FILE      write the table (pool, instance, energy)
    .venv/bin/python verify/expected_energy.py --check         the stored table against the instances that are here, exact

The reported loss uses it (gap.random_value). It is stored so that the results can be reproduced without the MQLib graphs."""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from qubo_portfolio import paths
from qubo_portfolio.data import instances, layout

POOLS = ("mqlib", "generated")


def energy(item: tuple[str, str]) -> float:
    q, _, _, w = instances.coefficients(*item)
    return float(q.sum() / 2 + w.sum() / 4)


def items() -> list[tuple[str, str]]:
    out = []
    for pool in POOLS:
        with open(paths.DATA / layout.path("bounds", pool), newline="") as f:
            out += [(pool, r["instance"]) for r in csv.DictReader(f)]
    return out


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = a.add_mutually_exclusive_group(required=True)
    what.add_argument("--out", type=Path)
    what.add_argument("--check", action="store_true")
    a.add_argument("--workers", type=int, default=4)
    args = a.parse_args()
    every = items()
    here = [x for x in every if (paths.DATA / layout.path("instance", *x)).exists()]
    with ProcessPoolExecutor(args.workers) as ex:
        found = dict(zip(here, ex.map(energy, here, chunksize=16)))
    if args.out:
        if len(here) < len(every):
            raise SystemExit(f"{len(every) - len(here)} instances are not here; scripts/download_mqlib.py --all")
        with open(args.out, "x", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["pool", "instance", "energy"])
            w.writerows([*k, "%.17g" % v] for k, v in found.items())
        print(f"{len(found)} instances")
        return 0
    with open(paths.EXPECTED_ENERGY, newline="") as f:
        stored = {(r["pool"], r["instance"]): float(r["energy"]) for r in csv.DictReader(f)}
    wrong = [k for k, v in found.items() if stored.get(k) != v]
    print(f"{len(found) - len(wrong)} of {len(found)} energies equal; {len(every) - len(here)} instances not here, NOT checked" + (f"; first difference: {wrong[0]}" if wrong else ""))
    return 1 if wrong or set(stored) != set(every) or not found else 0


if __name__ == "__main__":
    sys.exit(main())
