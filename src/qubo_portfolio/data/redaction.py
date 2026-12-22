"""Private details taken out of the release's copies of text files. The rules (what to look for, what to write instead) are the
packer's own file, since they spell out what must not be published; this module only applies them."""
from __future__ import annotations

import csv
import gzip
import io
import re
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

TEXT = (".csv", ".json", ".jsonl", ".log", ".md", ".py", ".tex", ".txt", ".yaml", ".html")


@dataclass(frozen=True)
class Rule:
    """`needle`: plain text every match contains (a quick test before the pattern); `suffixes`: the file types it applies to."""
    name: str
    needle: bytes
    pattern: re.Pattern[bytes]
    replacement: bytes
    suffixes: tuple[str, ...]


def read_rules(path: Path) -> list[Rule]:
    """A CSV with the columns name, needle, pattern, replacement, suffixes (space-separated; empty: every text file). A pattern with
    a comma is quoted; a row with another number of columns, or a replacement its own pattern matches, is refused."""
    with open(path, newline="") as f:
        head, *rows = list(csv.reader(f))
    if head != ["name", "needle", "pattern", "replacement", "suffixes"] or any(len(r) != len(head) for r in rows):
        raise ValueError(f"{path}: a row without exactly the columns name, needle, pattern, replacement, suffixes")
    rules = [Rule(name, needle.encode(), re.compile(pattern.encode()), new.encode(), tuple(suffixes.split()) or TEXT)
             for name, needle, pattern, new, suffixes in rows]
    if bad := [r.name for r in rules if r.pattern.search(r.replacement)]:
        raise ValueError(f"{path}: the replacement still matches the pattern: {bad}")
    return rules


def kind(path: str) -> str:
    """The file's type, without a final .gz."""
    p = PurePosixPath(path)
    return PurePosixPath(p.stem).suffix if p.suffix == ".gz" else p.suffix


def redact(path: str, content: bytes, rules: Sequence[Rule]) -> bytes:
    """The content with every match replaced; the same bytes when nothing matches. A .gz file is matched on what it holds."""
    if kind(path) not in TEXT:
        return content
    packed = path.endswith(".gz")
    before = after = gzip.decompress(content) if packed else content
    for r in rules:
        if kind(path) in r.suffixes and r.needle in after:
            after = r.pattern.sub(r.replacement, after)
    if after == before:
        return content
    return gzip.compress(after, mtime=0) if packed else after


def remaining(path: str, content: bytes, rules: Sequence[Rule]) -> list[str]:
    """The names of the rules that still match in a file of any type, its name included; .gz and .npz files are opened."""
    parts = [path.encode()]
    if path.endswith(".gz"):
        parts.append(gzip.decompress(content))
    elif path.endswith(".npz"):
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            parts += [z.read(n) for n in z.namelist()]
    else:
        parts.append(content)
    text = kind(path) in TEXT
    return [r.name for r in rules if (kind(path) in r.suffixes or not text and r.suffixes == TEXT)
            and any(r.needle in p and r.pattern.search(p) for p in parts)]
