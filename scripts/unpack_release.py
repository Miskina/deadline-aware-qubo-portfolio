"""Unpacks the downloaded archives into the data folder, every archive and file checked against the release's lists.

    .venv/bin/python scripts/unpack_release.py FOLDER [--data data] [--parts results processed ...]

FOLDER holds ARCHIVES.csv, INDEX.csv, FILES.csv.gz, EXTERNAL.csv.gz, ORIGINAL.csv and the archives that were downloaded (any of them; the others are named and left).
A file that is already there is kept if it is the released one; nothing is ever replaced. The MQLib instances are not included:
EXTERNAL.csv.gz lists them. Afterwards `python -m qubo_portfolio.data.index verify --hash UNIT ...` checks the data folder again."""
import argparse
import shutil
from collections.abc import Sequence
from pathlib import Path

from qubo_portfolio import paths
from qubo_portfolio.data import archives

LISTS = (archives.INDEX, archives.FILES, "EXTERNAL.csv.gz", "ORIGINAL.csv")


def same_list(a: Path, b: Path) -> bool:
    """The same release's list; the index's column `verified` changes with every check of the data folder."""
    rows = [[{k: v for k, v in r.items() if k != "verified"} for r in archives.read_rows(f)] for f in (a, b)]
    return rows[0] == rows[1]


def unpack_parts(folder: Path, data: Path, parts: Sequence[str] = ()) -> None:
    """The named parts, or all that are in `folder`, into `data`, with the release's lists."""
    listed = {f["path"]: f["sha256"] for f in archives.read_rows(folder / archives.FILES)}
    rows = {r["archive"].removesuffix(".tar.zst"): r for r in archives.read_rows(folder / archives.ARCHIVES)}
    if unknown := set(parts) - set(rows):
        raise SystemExit(f"no such part: {sorted(unknown)}; the parts are {sorted(rows)}")
    lists = [(folder / name, data / name) for name in LISTS]
    for source, target in lists:   # before anything is written
        if target.exists() and not same_list(source, target):
            raise SystemExit(f"{target} is another version's list; unpack into a new folder with --data")
    data.mkdir(parents=True, exist_ok=True)
    for source, target in lists:
        if not target.exists():
            shutil.copyfile(source, target)
    for part in parts or rows:
        r, source = rows[part], folder / rows[part]["archive"]
        if not source.exists():
            if parts:
                raise SystemExit(f"{source} is missing")
            print(f"{part}: not downloaded, left out")
            continue
        if archives.sha256(source) != r["sha256"]:
            raise SystemExit(f"{source}: damaged (another sha256); delete it and download it again")
        n = archives.unpack(source, data, listed)
        if n != int(r["files"]):
            raise SystemExit(f"{part}: {n} files, {r['files']} expected")
        print(f"{part}: {n} files checked", flush=True)


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("folder", type=Path)
    a.add_argument("--data", type=Path, default=paths.DATA)
    a.add_argument("--parts", nargs="+", default=[])
    args = a.parse_args()
    unpack_parts(args.folder, args.data, args.parts)


if __name__ == "__main__":
    main()
