"""Downloads MQLib's Max-Cut graphs into the data folder and checks each against the data's file list.

    .venv/bin/python scripts/download_mqlib.py                 the graphs of the validation and test instances (622)
    .venv/bin/python scripts/download_mqlib.py --training      those the features are computed from, to train the predictors again
                                                               (2,264, 0.4 GB; reads the measured call times under data/)
        [--all | --training | --instances NAME ...] [--data data] [--workers 8]

The graphs are MQLib's (Dunning, Gupta and Silberholz), from the library's public storage; they are not part of our data. The paper's
results can be reproduced without them; only their features cannot be computed again. A file that is already there is kept if it is the listed one; nothing
is ever replaced."""
import argparse
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from qubo_portfolio import paths
from qubo_portfolio.data import archives, datasets, layout

SOURCE = "https://mqlibinstances.s3.amazonaws.com"
TRIES = 3


def expected(data: Path) -> dict[str, str]:
    """{path under data/: sha256}: from the release's EXTERNAL.csv.gz where it was unpacked, else from the data index."""
    lists = [data / "EXTERNAL.csv.gz", paths.FILES]
    return {r["path"]: r["sha256"] for r in archives.read_rows(next(f for f in lists if f.exists())) if r["path"].startswith("raw/instances/mqlib/")}


def fetch(path: str, digest: str, data: Path) -> str:
    """"kept", "downloaded" or what went wrong."""
    target = data / path
    if target.exists():
        return "kept" if archives.sha256(target) == digest else "another file is in its place"
    part, problem = target.with_name(target.name + ".part"), ""
    for _ in range(TRIES):
        try:
            with urllib.request.urlopen(f"{SOURCE}/{target.name}", timeout=60) as r:
                part.write_bytes(r.read())
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            problem = str(e)
            continue
        if archives.sha256(part) == digest:
            part.replace(target)
            return "downloaded"
        problem = "not the file the paper used (another sha256)"
    part.unlink(missing_ok=True)
    return problem


def training_graphs(data: Path) -> list[str]:
    """The Max-Cut graphs among the instances whose features the predictors are fitted and checked on: the paper's, and every other one with
    a measured call of SA, whose model reads a feature that MQLib does not publish."""
    from qubo_portfolio.features.tables import needed     # reads the measurements
    return [n for n, pool in needed(data).items() if pool == "mqlib"]


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = a.add_mutually_exclusive_group()
    which.add_argument("--all", action="store_true")
    which.add_argument("--training", action="store_true")
    which.add_argument("--instances", nargs="+")
    a.add_argument("--data", type=Path, default=paths.DATA)
    a.add_argument("--workers", type=int, default=8)
    args = a.parse_args()
    listed = expected(args.data)
    if args.all:
        wanted = sorted(listed)
    else:
        batches = [n for b in datasets.batches("batches") for n in b["instances"]]
        pool = {n: r["pool"] for n, r in datasets.instances().items()}
        names = args.instances or (training_graphs(args.data) if args.training else sorted({n for n in batches if pool[n] == "mqlib"}))
        wanted = [str(layout.path("instance", "mqlib", n)) for n in names]
    if unknown := [p for p in wanted if p not in listed]:
        raise SystemExit(f"not in the file list: {unknown[:5]}")
    (args.data / "raw/instances/mqlib").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as pool:
        results = dict(zip(wanted, pool.map(lambda p: fetch(p, listed[p], args.data), wanted)))
    failed = {p: r for p, r in results.items() if r not in ("kept", "downloaded")}
    print(f"{len(wanted)} graphs: {sum(r == 'downloaded' for r in results.values())} downloaded, {sum(r == 'kept' for r in results.values())} already there, {len(failed)} failed")
    for p, r in list(failed.items())[:20]:
        print(f"  {p}: {r}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
