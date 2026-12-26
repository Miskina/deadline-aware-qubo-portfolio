"""What a result was made from: every file read, the code, and how it was run.

    python -m qubo_portfolio.evaluation.experiment.provenance results/paper_full/objectives/validation

prints the chain from a results folder back to the measured data, and fails where a file is no longer the one recorded.

The files are recorded while they are read, not listed by hand: `Reads` notes every file opened under data/, datasets/ and results/, in
this process and in the ones forked from it. A file of data/ is recorded as its unit with the unit's hash in data/INDEX.csv (that the files
on disk are the index's is checked by `qubo_portfolio.data.index verify`); any other file with its own hash."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

from ... import paths
from ...data import index

PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm")
MANIFEST = "manifest.json"


class Reads:
    """The files opened for reading since it was made, and the code as it was then; `code`: folders of source files besides the package.
    Make it first: what was read before is not seen."""

    def __init__(self, *code: Path) -> None:
        self.code = code_version(*code)
        self.started = time.perf_counter()
        self._log = tempfile.TemporaryFile("a+b", buffering=0)   # shared with forked processes; appended to line by line
        self._roots = tuple(f"{p}{os.sep}" for p in (paths.DATA, paths.DATASETS, paths.OUTPUTS))
        self._seen: set[str] = set()
        sys.addaudithook(self._opened)

    def _opened(self, event: str, args: tuple[Any, ...]) -> None:
        if event != "open" or not isinstance(args[0], str | os.PathLike) or (isinstance(args[2], int) and args[2] & (os.O_WRONLY | os.O_RDWR)):
            return
        path = os.path.abspath(os.fspath(args[0]))
        if isinstance(path, str) and path.startswith(self._roots) and path not in self._seen:
            self._seen.add(path)
            os.write(self._log.fileno(), f"{path}\n".encode())

    def fingerprint(self, *folders: Path) -> str:
        """The code, the data index and the files of these folders (trained models): what a kept part of a run must have been made with."""
        files = [index.sha256(p) for f in folders for p in sorted(f.rglob("*")) if p.is_file()]
        return hashlib.sha256("".join([self.code["sha256"], index.sha256(paths.INDEX), *files]).encode()).hexdigest()

    def files(self) -> list[Path]:
        self._log.seek(0)
        return [Path(p) for p in sorted(set(self._log.read().decode().splitlines()))]

    def record(self, without: Path | None = None) -> dict[str, Any]:
        """The record so far; `without`: a folder of the run's own temporary files."""
        files = [f for f in self.files() if without is None or not f.is_relative_to(without.resolve())]
        return {"inputs": inputs(files), "code": self.code, "command": command(), "seconds": round(time.perf_counter() - self.started, 1),
                "python": platform.python_version(), "packages": {p: version(p) for p in PACKAGES}}


def inputs(files: list[Path]) -> dict[str, str]:
    """{unit of data/, or path from the repository: sha256}."""
    unit_of, tree = {f["path"]: f["unit"] for f in index.read_files()}, {r["unit"]: r["tree_sha256"] for r in index.read()}
    out: dict[str, str] = {}
    for f in files:
        if f in (paths.INDEX, paths.FILES) or not f.is_file():
            continue
        unit = unit_of.get(str(f.relative_to(paths.DATA))) if f.is_relative_to(paths.DATA) else None
        name = f"unit {unit}" if unit else shown(f)
        out[name] = tree[unit] if unit else index.sha256(f)
    return dict(sorted(out.items()))


def shown(path: Path) -> str:
    """The path from the repository's folder: no home folder or user name in a record."""
    for root, name in ((paths.DATA, "data/"), (paths.REPO, "")):
        if path.is_relative_to(root):
            return f"{name}{path.relative_to(root)}"
    return path.name


def code_hash(*folders: Path) -> str:
    """One hash over the package's source files and those of `folders`."""
    h = hashlib.sha256()
    for folder in (paths.REPO / "src/qubo_portfolio", *folders):
        for p in sorted(folder.rglob("*.py")):
            h.update(f"{shown(p)}\n".encode() + p.read_bytes())
    return h.hexdigest()


def code_version(*folders: Path) -> dict[str, Any]:
    """The hash of the source files and, in a git repository, the commit and whether these files differ from it."""
    def git(*args: str) -> str | None:
        r = subprocess.run(["git", "-C", str(paths.REPO), *args], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    changed = git("status", "--porcelain", "--", "src", *map(str, folders))
    return {"sha256": code_hash(*folders), "commit": git("rev-parse", "HEAD"), "uncommitted_changes": None if changed is None else bool(changed)}


def command() -> str:
    spec = getattr(sys.modules["__main__"], "__spec__", None)
    script = f"-m {spec.name}" if spec else shown(Path(sys.argv[0]).resolve())
    return " ".join(["python", script, *(shown(Path(a)) if os.path.isabs(a) else a for a in sys.argv[1:])])


def write_files(folder: Path, files: dict[str, str], record: dict[str, Any]) -> None:
    """The text files of a report {name: content} and their manifest, in a new folder."""
    folder.mkdir(parents=True)
    for name, content in files.items():
        (folder / name).write_text(content)
    write_manifest(folder, record)


def write_manifest(folder: Path, record: dict[str, Any]) -> None:
    """The manifest of the files in the folder."""
    manifest = {"made": record, "files": {p.name: index.sha256(p) for p in sorted(folder.iterdir())}}
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")


def changed(manifest: Path) -> list[str]:
    """The files beside a manifest that are missing or not the ones it was written for."""
    m = json.loads(manifest.read_text())
    own: dict[str, str] = m.get("files") or m["tables"]
    return [name for name, then in own.items() if not (f := manifest.parent / name).is_file() or index.sha256(f) != then]


def trace(folder: Path, depth: int = 0, seen: set[Path] | None = None) -> tuple[list[str], int]:
    """(the chain as lines, the number of files or units that are not the recorded ones)."""
    seen = set() if seen is None else seen
    seen.add(folder)
    m = json.loads((folder / MANIFEST).read_text())
    made, own = m["made"], m.get("files") or m["tables"]
    pad, bad = "  " * depth, 0
    code = made["code"]
    lines = [f"{pad}{shown(folder)}   {made['command']}", f"{pad}  code {code['sha256'][:12]}, commit {(code['commit'] or 'unknown')[:12]}"
             + (" with uncommitted changes" if code["uncommitted_changes"] else "")]

    def compare(name: str, now: str | None, then: str) -> None:
        nonlocal bad
        bad += now != then
        lines.append(f"{pad}  {then[:12]}  {name}" + ("" if now == then else f"   CHANGED: now {now[:12] if now else 'missing'}"))

    for name, then in own.items():
        compare(name, index.sha256(folder / name) if (folder / name).is_file() else None, then)
    units, before = {r["unit"]: r["tree_sha256"] for r in index.read()}, []
    lines.append(f"{pad}  made from")
    for name, then in made["inputs"].items():
        if name.startswith("unit "):
            compare(name, units.get(name.removeprefix("unit ")), then)
            continue
        path = paths.DATA / name.removeprefix("data/") if name.startswith("data/") else paths.REPO / name
        compare(name, index.sha256(path) if path.is_file() else None, then)
        if path.is_relative_to(paths.OUTPUTS) and (path.parent / MANIFEST).is_file() and path.parent not in seen:
            before.append(path.parent)
            seen.add(path.parent)
    for f in before:
        more, wrong = trace(f, depth + 1, seen)
        lines += more
        bad += wrong
    return lines, bad


if __name__ == "__main__":
    found, wrong = trace(Path(sys.argv[1]).resolve())
    print("\n".join(found) + f"\n{'every file is the recorded one' if not wrong else f'{wrong} files are not the recorded ones'}")
    sys.exit(bool(wrong))
