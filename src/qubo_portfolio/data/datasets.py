"""Data set descriptions: datasets/<name>.json. A description names what a task uses; the data itself is under data/.

    datasets/instances.json   the master list: every instance once, with pool, size n, family, split (and duplicate group)
    a task file               name, description, and one or two plain payloads:
                                "instances": [names]                          which instances
                                "batches":   [{split, size, batch, instances}] jobs that arrive together
                                "sources":   {configuration: [paths]}          measurement runs a model is fitted on

    python -m qubo_portfolio.data.datasets list
    python -m qubo_portfolio.data.datasets show NAME
    python -m qubo_portfolio.data.datasets files NAME [KIND ...]   every path the data set needs (layout.py says where)
    python -m qubo_portfolio.data.datasets check [NAME ...]        those paths against the index; marks the units as read
"""
import argparse
import json
from collections import Counter

from .. import paths
from . import archives, index, layout

MASTER = "instances"
RECORD = ("name", "pool", "n", "family", "split")


def _read(name):
    file = paths.DATASETS / f"{name}.json"
    if not file.exists():
        raise ValueError(f"no data set {name!r} in {paths.DATASETS}")
    d = json.loads(file.read_text())
    if d.get("name") != name or not d.get("description"):
        raise ValueError(f"{file.name}: needs \"name\": \"{name}\" and a description")
    return d


def instances():
    """The master list as {name: record}."""
    records = _read(MASTER)["instances"]
    for r in records:
        if any(k not in r for k in RECORD) or r["pool"] not in layout.POOLS or r["split"] not in layout.SPLITS:
            raise ValueError(f"{MASTER}.json: bad record {r}")
    by_name = {r["name"]: r for r in records}
    if len(by_name) != len(records):
        raise ValueError(f"{MASTER}.json: a name occurs twice")
    return by_name


def load(name):
    """A description, checked: its instances are in the master list, its batches name only its own instances."""
    d, master = _read(name), instances()
    if name == MASTER:
        return d
    known = set(master)
    if "instances" in d:
        listed = d["instances"]
        unknown = [x for x in listed if x not in known]
        if unknown or len(set(listed)) != len(listed):
            raise ValueError(f"{name}.json: instances not in the master list or repeated, e.g. {(unknown or listed)[:3]}")
        known = set(listed)
    for b in d.get("batches", []):
        members = b.get("instances", [])
        if b.get("split") not in layout.SPLITS or b.get("size") != len(members) or len(set(members)) != len(members):
            raise ValueError(f"{name}.json: bad batch {b}")
        outside = [x for x in members if x not in known]
        if outside:
            raise ValueError(f"{name}.json: batch {b['split']} {b['size']} {b['batch']} names {outside[0]}, which is not in the data set")
    for conf, paths in source_lists(d):
        if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
            raise ValueError(f"{name}.json: the sources of {conf} must be a list of paths")
    return d


def source_lists(d):
    """(configuration, paths) of the sources and of the base sources: a configuration can have both."""
    return [*d.get("sources", {}).items(), *d.get("base_sources", {}).items()]


def names(name):
    """The instances of a data set, in its order (for a file with batches only: in order of first appearance)."""
    d = load(name)
    if name == MASTER:
        return [r["name"] for r in d["instances"]]
    if "instances" in d:
        return list(d["instances"])
    return list(dict.fromkeys(x for b in d.get("batches", []) for x in b["instances"]))


def split(name, which):
    master = instances()
    return [x for x in names(name) if master[x]["split"] == which]


def batches(name):
    return load(name).get("batches", [])


def sources(name):
    return load(name).get("sources", {})


def files(name, kinds=None):
    """Every path under data/ that the instances of a data set need, for the given kinds (default: all of layout.py)."""
    kinds = list(kinds or [*layout.PER_INSTANCE, *layout.PER_POOL])
    master, mine = instances(), names(name)
    found = []
    for kind in kinds:
        if kind in layout.PER_POOL:
            found += [p for pool in sorted({master[x]["pool"] for x in mine}) for p in layout.paths(kind, pool)]
        elif kind in layout.PER_INSTANCE:
            found += [p for x in mine for p in layout.paths(kind, master[x]["pool"], x)]
        else:
            raise ValueError(f"no kind {kind!r}; known: {[*layout.PER_INSTANCE, *layout.PER_POOL]}")
    return found


def check(name):
    """The files and measurement folders of a data set against the index. Returns (missing, not made yet, another's: MQLib's graphs, which
    the released data lists and does not hold, scripts/download_mqlib.py); marks the units read."""
    d = load(name)
    rows = index.read()
    unit_of = {f["path"]: f["unit"] for f in index.read_files()}
    to_make = [r["path"] for r in rows if r["state"] in index.ABSENT]
    present = {r["path"]: r["unit"] for r in rows if r["state"] not in index.ABSENT}
    listed = {r["path"] for r in archives.read_rows(paths.EXTERNAL)} if paths.EXTERNAL.exists() else set()
    missing, later, others, touched = [], [], [], set()
    for p in files(name) if names(name) else []:
        if p in unit_of:
            touched.add(unit_of[p])
        elif any(p == t or p.startswith(t + "/") for t in to_make):
            later.append(p)
        elif p in listed:
            others.append(p)
        else:
            missing.append(p)
    for conf, folders in source_lists(d):
        for p in folders:
            unit = next((u for base, u in present.items() if p == base or p.startswith(base + "/")), None)
            if unit is None or not any(q == p or q.startswith(p + "/") for q in unit_of):
                missing.append(p)
            else:
                touched.add(unit)
    for r in rows:
        if r["unit"] in touched:
            r["read_by"] = ";".join(sorted(set(filter(None, r["read_by"].split(";"))) | {f"dataset:{name}"}))
    index.write(rows)
    return missing, later, others


def describe(name):
    d = load(name)
    print(f"{d['name']}: {d['description']}")
    mine, master = names(name), instances()
    if mine:
        by = Counter((master[x]["pool"], master[x]["split"]) for x in mine)
        print(f"  {len(mine)} instances: " + ", ".join(f"{pool} {s} {by[pool, s]}" for pool in layout.POOLS for s in layout.SPLITS if by[pool, s]))
    if d.get("batches"):
        by = Counter((b["split"], b["size"]) for b in d["batches"])
        print(f"  {len(d['batches'])} batches: " + ", ".join(f"{s} size {k}: {n}" for (s, k), n in sorted(by.items())))
    for key in ("sources", "base_sources"):
        for conf, paths in d.get(key, {}).items():
            print(f"  {key[:-1]} {conf}: {len(paths)} folder(s)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("list", "show", "files", "check"))
    parser.add_argument("args", nargs="*")
    a = parser.parse_args()
    every = sorted(f.stem for f in paths.DATASETS.glob("*.json"))
    if a.command == "list":
        for name in every:
            print(f"{name:14s} {_read(name)['description']}")
    elif a.command == "check":
        bad = 0
        for name in a.args or every:
            missing, later, others = check(name)
            bad += bool(missing)
            note = f"; {len(later)} files not made yet (e.g. {later[0]})" if later else ""
            note += f"; {sum((paths.DATA / p).exists() for p in others)} of its {len(others)} MQLib graphs downloaded" if others else ""
            print(f"{'FAIL' if missing else 'ok  '} {name}" + (f": {len(missing)} not in the index (e.g. {missing[0]})" if missing else "") + note)
        raise SystemExit(1 if bad else 0)
    elif not a.args:
        parser.error(f"{a.command} needs a data set name")
    elif a.command == "show":
        describe(a.args[0])
    else:
        print("\n".join(files(a.args[0], a.args[1:])))


if __name__ == "__main__":
    main()
