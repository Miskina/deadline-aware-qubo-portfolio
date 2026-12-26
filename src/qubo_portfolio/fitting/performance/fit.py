"""Trains the forest and the kNN on every training instance, into a new folder in the format of the stored models.

    python -m qubo_portfolio.fitting.performance.fit FOLDER [--settings TUNED/settings.json] [--features FOLDER] [--threads 4]

Without --settings the paper's hyperparameters are used; tuning.py writes the file."""
import argparse
import dataclasses
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ... import paths
from ...evaluation.experiment import provenance
from ...prediction.performance import NearestNeighbours, Standardiser
from ...prediction.performance.store import save_standardiser
from . import targets, training_set
from .forest import Grower


@dataclass(frozen=True)
class Settings:
    """The hyperparameters; the defaults are the paper's."""
    trees: int = 100
    leaf_size: int = 1
    k: int = 7
    seed: int = 0


def fit(folder: Path, settings: Settings, threads: int, features: Path | None = None) -> None:
    data = training_set.load(features)
    standardiser = Standardiser.fit(data.features)
    x = standardiser(data.features)
    y = targets.load(data.pools, data.names, threads)
    forest = Grower(x, y, settings.leaf_size, settings.seed, threads).forest(settings.trees)
    folder.mkdir(parents=True)
    save_standardiser(standardiser, folder)
    (folder / "train.txt").write_text("\n".join(data.names) + "\n")
    NearestNeighbours(x, settings.k).save(folder)
    forest.save(folder)


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("folder", type=Path)
    a.add_argument("--settings", type=Path)
    a.add_argument("--features", type=Path, default=paths.FEATURES, help="a folder of qubo_portfolio.features.tables; default: the stored one")
    a.add_argument("--threads", type=int, default=4)
    args = a.parse_args()
    if args.folder.exists():
        raise SystemExit(f"{args.folder} exists; a fit never overwrites")
    reads, t0 = provenance.Reads(), time.perf_counter()
    chosen: dict[str, Any] = json.loads(args.settings.read_text()) if args.settings else {}
    settings = Settings(**chosen)
    fit(args.folder, settings, args.threads, args.features)
    provenance.write_manifest(args.folder, reads.record() | {"settings": dataclasses.asdict(settings), "threads": args.threads})
    print(f"{settings}: {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
