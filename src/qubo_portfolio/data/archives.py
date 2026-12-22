"""The release's archives: one <part>.tar.zst per part, beside the lists a reader checks them with.

    ARCHIVES.csv     archive, files, bytes unpacked, bytes, sha256
    INDEX.csv        the data index of what is included (data/index.py), with the hashes of the released files
    FILES.csv.gz     every released file: unit, path under data/, bytes, sha256

Written by scripts/pack_release.py, read by scripts/unpack_release.py. The same files give the same archive: names sorted, one fixed
time, no owner."""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import os
import tarfile
from collections.abc import Iterable, Iterator, Mapping
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import zstandard

ARCHIVES, INDEX, FILES = "ARCHIVES.csv", "INDEX.csv", "FILES.csv.gz"
TIME = 1767225600   # 1 January 2026, for every member


class ReleaseError(RuntimeError):
    """An archive or a file that is not what the release's lists say."""


@dataclass(frozen=True)
class Member:
    """A file as released: its path under data/ and its content."""
    path: str
    content: bytes


@dataclass(frozen=True)
class Archive:
    archive: str
    files: int
    unpacked: int
    bytes: int
    sha256: str


def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pack(target: Path, members: Iterable[Member], level: int = 19, threads: int = 4) -> Archive:
    """Writes the members, in the order given, to `target`; never overwrites. A failed archive is not left behind."""
    part, files, unpacked = target.with_name(target.name + ".part"), 0, 0
    if target.exists():
        raise ReleaseError(f"{target} exists; not overwritten")
    try:
        with open(part, "wb") as raw, zstandard.ZstdCompressor(level=level, threads=threads, write_checksum=True).stream_writer(raw) as z:
            with tarfile.open(fileobj=z, mode="w|", format=tarfile.PAX_FORMAT) as tar:
                for m in members:
                    info = tarfile.TarInfo(m.path)
                    info.size, info.mtime, info.mode = len(m.content), TIME, 0o644
                    tar.addfile(info, io.BytesIO(m.content))
                    files, unpacked = files + 1, unpacked + len(m.content)
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)
    return Archive(target.name, files, unpacked, target.stat().st_size, sha256(target))


def read(source: Path) -> Iterator[Member]:
    """The archive's files. Anything but a plain file with a path inside the data folder is refused."""
    with open(source, "rb") as raw, closing(zstandard.ZstdDecompressor().stream_reader(raw)) as z:
        with tarfile.open(fileobj=z, mode="r|") as tar:
            for info in tar:
                inside = Path(info.name)
                content = tar.extractfile(info) if info.isfile() else None
                if content is None or inside.is_absolute() or ".." in inside.parts:
                    raise ReleaseError(f"{source.name}: {info.name!r} is not a plain file inside the data folder")
                yield Member(info.name, content.read())


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    text = io.StringIO()
    w = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    data = text.getvalue().encode()
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def read_rows(path: Path) -> list[dict[str, str]]:
    data = path.read_bytes()
    return list(csv.DictReader(io.StringIO((gzip.decompress(data) if path.suffix == ".gz" else data).decode(), newline="")))


def unpack(source: Path, data: Path, listed: Mapping[str, str]) -> int:
    """Writes the archive's files under `data`, each checked against its listed sha256 before it is written. A file that is there
    with the listed content is kept; one with other content is refused, never replaced. Returns the number of files."""
    n = 0
    for m in read(source):
        if hashlib.sha256(m.content).hexdigest() != listed.get(m.path):
            raise ReleaseError(f"{source.name}: {m.path} is not the file the release lists")
        target = data / m.path
        if target.exists():
            if sha256(target) != listed[m.path]:
                raise ReleaseError(f"{target} exists with other content; not replaced")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(m.content)
        n += 1
    return n
