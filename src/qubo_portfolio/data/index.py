"""The data index: data/INDEX.csv (one row per unit) and data/FILES.csv.gz (one row per file, with its sha256).

    python -m qubo_portfolio.data.index status              counts by level and state, and the rows that need attention
    python -m qubo_portfolio.data.index show UNIT           one unit in full
    python -m qubo_portfolio.data.index find TEXT           units whose id or path contains TEXT
    python -m qubo_portfolio.data.index build [UNIT ...]    count and hash the files under data/; writes both tables
    python -m qubo_portfolio.data.index verify [UNIT ...] [--hash]   the files under data/ against the tables

A unit's tree hash is the sha256 of its sorted lines "<path inside the unit>\\t<sha256 of the file>\\n".
Where the files of a unit come from (a link, a download) is not this module's business: it reads what is under data/.
"""
import argparse
import csv
import datetime
import gzip
import hashlib
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from .. import paths

ABSENT = ("to_make",)   # states of units that have no files yet


def read(path=None):
    with open(path or paths.INDEX, newline="") as f:
        return list(csv.DictReader(f))


def write(rows, path=None):
    with open(path or paths.INDEX, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read_files():
    if not paths.FILES.exists():
        return []
    with gzip.open(paths.FILES, "rt", newline="") as f:
        return list(csv.DictReader(f))


def unit_files(path):
    """(path inside the unit, file) for every file of the unit at data/<path>. A link is followed only where it sits inside
    data/ itself; links found beyond one (inside whatever it points to) are not."""
    found = []

    def walk(real, inside, ours):
        if real.is_symlink():
            if not ours:
                return
            real, ours = real.resolve(), False
        if real.is_file():
            found.append((inside, real))
        elif real.is_dir():
            for name in sorted(os.listdir(real)):
                walk(real / name, f"{inside}/{name}".lstrip("/"), ours)

    walk(paths.DATA / path, "", True)
    return found


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def tree_hash(pairs):
    h = hashlib.sha256()
    for inside, digest in sorted(pairs):
        h.update(f"{inside}\t{digest}\n".encode())
    return h.hexdigest()


def select(rows, units):
    chosen = [r for r in rows if r["state"] not in ABSENT and (not units or r["unit"] in units)]
    unknown = set(units) - {r["unit"] for r in chosen}
    if unknown:
        raise SystemExit(f"no unit with files: {sorted(unknown)}")
    return chosen


def full_path(row, inside):
    return row["path"] + ("/" + inside if inside else "")


def build(units):
    rows = read()
    listed = {}
    for f in read_files():
        listed.setdefault(f["unit"], []).append(f)
    for row in select(rows, units):
        files = unit_files(row["path"])
        if not files:
            raise SystemExit(f"{row['unit']}: nothing under data/{row['path']}")
        with ThreadPoolExecutor(8) as pool:
            digests = list(pool.map(sha256, (f for _, f in files)))
        listed[row["unit"]] = [dict(unit=row["unit"], path=full_path(row, inside), bytes=f.stat().st_size, sha256=d)
                               for (inside, f), d in zip(files, digests)]
        row.update(files=len(files), bytes=sum(e["bytes"] for e in listed[row["unit"]]),
                   tree_sha256=tree_hash((inside, d) for (inside, _), d in zip(files, digests)), verified="")
        print(f"{row['unit']}: {row['files']} files, {human(int(row['bytes']))}")
    write(rows)
    with gzip.open(paths.FILES, "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["unit", "path", "bytes", "sha256"], lineterminator="\n")
        w.writeheader()
        for unit in sorted(listed):
            w.writerows(listed[unit])


def verify(units, full):
    """The files under data/ against the two tables. Reports; the only thing it changes is the column `verified`."""
    rows = read()
    expected = {}
    for f in read_files():
        expected.setdefault(f["unit"], {})[f["path"]] = f
    chosen, bad = select(rows, units), 0
    for row in chosen:
        want, problems = expected.get(row["unit"], {}), []
        have = {full_path(row, inside): f for inside, f in unit_files(row["path"])}
        if not want:
            problems.append("no file list: run build")
        else:
            missing, extra = sorted(set(want) - set(have)), sorted(set(have) - set(want))
            if missing:
                problems.append(f"{len(missing)} missing (e.g. {missing[0]})")
            if extra:
                problems.append(f"{len(extra)} unexpected (e.g. {extra[0]})")
            sizes = sorted(p for p in want if p in have and have[p].stat().st_size != int(want[p]["bytes"]))
            if sizes:
                problems.append(f"{len(sizes)} with another size (e.g. {sizes[0]})")
            if full and not problems:
                paths = sorted(want)
                with ThreadPoolExecutor(8) as pool:
                    digests = list(pool.map(sha256, (have[p] for p in paths)))
                changed = [p for p, d in zip(paths, digests) if d != want[p]["sha256"]]
                if changed:
                    problems.append(f"{len(changed)} with another hash (e.g. {changed[0]})")
        if problems:
            bad += 1
            row["verified"] = ""
            print(f"FAIL {row['unit']}: " + "; ".join(problems))
        else:
            if full or not row.get("verified", "").endswith(" hash"):   # a size check never replaces a hash check's stamp
                row["verified"] = f"{datetime.date.today().isoformat()} {'hash' if full else 'size'}"
    write(rows)
    print(f"{len(chosen) - bad} of {len(chosen)} units verified ({'hashes' if full else 'presence and sizes'})")
    return bad


def size(row):
    return int(row["bytes"]) if row["bytes"] else 0


def human(n):
    for unit in ("B", "kB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1000


def status(rows):
    table, volume = Counter(), Counter()
    for r in rows:
        table[r["level"], r["state"]] += 1
        volume[r["level"], r["state"]] += size(r)
    print(f"{'level':10s} {'state':11s} {'units':>5s} {'size':>10s}")
    for (level, state), n in sorted(table.items()):
        print(f"{level:10s} {state:11s} {n:5d} {human(volume[level, state]):>10s}")
    live = [r for r in rows if r["state"] not in ABSENT]
    attention = [(r, "no hash yet") for r in live if not r["tree_sha256"]]
    attention += [(r, "not verified") for r in live if r["tree_sha256"] and not r["verified"]]
    attention += [(r, "to make") for r in rows if r["state"] in ABSENT]
    print(f"read by no loader or gate yet: {sum(1 for r in live if not r['read_by'])} of {len(live)} units")
    for r, why in attention[:30]:
        print(f"  {why}: {r['unit']}")
    if len(attention) > 30:
        print(f"  ... and {len(attention) - 30} more")


def show(rows, unit):
    hits = [r for r in rows if r["unit"] == unit] or [r for r in rows if unit in r["unit"]]
    for r in hits[:5]:
        for key, value in r.items():
            if value:
                print(f"{key:12s} {value}")
        print()
    if not hits:
        print(f"no unit matches {unit!r}")


def find(rows, text):
    hits = [r for r in rows if text in r["unit"] or text in r["path"]]
    for r in hits[:40]:
        print(f"{r['state']:9s} {human(size(r)):>9s}  {r['path']}")
    print(f"{len(hits)} unit(s)" + (", first 40 shown" if len(hits) > 40 else ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("status", "show", "find", "build", "verify"))
    parser.add_argument("args", nargs="*")
    parser.add_argument("--hash", action="store_true", help="verify: also re-hash every file")
    a = parser.parse_args()
    if a.command == "build":
        build(a.args)
    elif a.command == "verify":
        raise SystemExit(1 if verify(a.args, a.hash) else 0)
    elif a.command == "status":
        status(read())
    elif not a.args:
        parser.error(f"{a.command} needs an argument")
    elif a.command == "show":
        show(read(), a.args[0])
    else:
        find(read(), a.args[0])


if __name__ == "__main__":
    main()
