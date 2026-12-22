"""The release's archives and the replacement of private details, on constructed files."""
import gzip
import io
import re
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np
import zstandard

from qubo_portfolio.data import archives, redaction
from qubo_portfolio.data.archives import Member, ReleaseError

RULES = [redaction.Rule("host", b"box9", re.compile(rb"\bbox9\b"), b"m1", redaction.TEXT),
         redaction.Rule("mail", b"@", re.compile(rb"\w+@\w+\.org"), b"removed", (".csv",))]


class Redaction(unittest.TestCase):
    def test_replaces_in_text_and_inside_gz(self):
        self.assertEqual(redaction.redact("a/b.json", b'{"host": "box9", "n": 1}', RULES), b'{"host": "m1", "n": 1}')
        new = redaction.redact("t.csv.gz", gzip.compress(b"x,ann@site.org\n"), RULES)
        self.assertEqual(gzip.decompress(new), b"x,removed\n")
        self.assertEqual(new, redaction.redact("t.csv.gz", gzip.compress(b"x,ann@site.org\n", mtime=5), RULES))

    def test_leaves_everything_else_untouched(self):
        for path, content in (("a.json", b"nothing here"), ("a.json", b"ann@site.org"), ("a.npy", b"box9"), ("a.csv.gz", gzip.compress(b"1,2\n", mtime=7))):
            self.assertIs(redaction.redact(path, content, RULES), content)

    def test_remaining_sees_binary_files_and_names(self):
        f = io.BytesIO()
        np.savez_compressed(f, note=np.array([b"made on box9"]))
        self.assertEqual(redaction.remaining("a.npz", f.getvalue(), RULES), ["host"])
        self.assertEqual(redaction.remaining("runs/box9/a.txt", b"", RULES), ["host"])
        self.assertEqual(redaction.remaining("a.json", b"m1", RULES), [])


    def test_rules_file(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "rules.csv"
            head = "name,needle,pattern,replacement,suffixes\n"
            f.write_text(head + 'mail,@,"\\w{1,9}@x",gone,.csv\n')
            self.assertEqual(redaction.redact("a.csv", b"ann@x", redaction.read_rules(f)), b"gone")
            for row in ("mail,@,\\w{1,9}@x,gone,.csv\n", "home,/home/,/home/\\w+,/home/user,\n"):   # an unquoted comma; matches itself
                f.write_text(head + row)
                with self.assertRaises(ValueError):
                    redaction.read_rules(f)


class Archives(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.members = [Member("raw/a|1.txt", b"one"), Member("raw/deep/b.npy", bytes(range(256)) * 9), Member("raw/empty.txt", b"")]
        self.listed = {m.path: archives.hashlib.sha256(m.content).hexdigest() for m in self.members}

    def test_round_trip_and_same_bytes_twice(self):
        a = archives.pack(self.root / "p.tar.zst", self.members, level=3)
        b = archives.pack(self.root / "q.tar.zst", self.members, level=3)
        self.assertEqual((a.files, a.unpacked, a.sha256), (3, 3 + 2304, b.sha256))
        self.assertEqual(archives.unpack(self.root / "p.tar.zst", self.root / "data", self.listed), 3)
        for m in self.members:
            self.assertEqual((self.root / "data" / m.path).read_bytes(), m.content)
        self.assertEqual(archives.unpack(self.root / "p.tar.zst", self.root / "data", self.listed), 3)   # again: kept

    def test_never_replaces(self):
        archives.pack(self.root / "p.tar.zst", self.members, level=3)
        with self.assertRaises(ReleaseError):
            archives.pack(self.root / "p.tar.zst", self.members)
        mine = self.root / "data/raw/a|1.txt"
        mine.parent.mkdir(parents=True)
        mine.write_bytes(b"mine")
        with self.assertRaises(ReleaseError):
            archives.unpack(self.root / "p.tar.zst", self.root / "data", self.listed)
        self.assertEqual(mine.read_bytes(), b"mine")

    def test_refuses_a_file_that_is_not_listed_as_it_is(self):
        archives.pack(self.root / "p.tar.zst", self.members, level=3)
        with self.assertRaises(ReleaseError):
            archives.unpack(self.root / "p.tar.zst", self.root / "data", self.listed | {"raw/a|1.txt": "0" * 64})
        self.assertFalse((self.root / "data/raw/a|1.txt").exists())

    def test_refuses_paths_outside_and_links(self):
        for info in (tarfile.TarInfo("../x"), tarfile.TarInfo("/x"), tarfile.TarInfo("link")):
            if info.name == "link":
                info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
            raw = io.BytesIO()
            with tarfile.open(fileobj=raw, mode="w") as t:
                t.addfile(info, io.BytesIO())
            f = self.root / "bad.tar.zst"
            f.write_bytes(zstandard.ZstdCompressor().compress(raw.getvalue()))
            with self.assertRaises(ReleaseError):
                list(archives.read(f))

    def test_a_failed_archive_is_not_left(self):
        def broken():
            yield self.members[0]
            raise ValueError("stop")
        with self.assertRaises(ValueError):
            archives.pack(self.root / "p.tar.zst", broken(), level=3)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_lists(self):
        for name in ("a.csv", "a.csv.gz"):
            archives.write_rows(self.root / name, [dict(path="x", note="a, b")])
            self.assertEqual(archives.read_rows(self.root / name), [dict(path="x", note="a, b")])


if __name__ == "__main__":
    unittest.main()
