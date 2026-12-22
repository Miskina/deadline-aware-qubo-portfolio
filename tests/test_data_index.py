"""The data index on a small constructed data folder: listing, hashing, verification, the queries."""
import contextlib
import io
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from qubo_portfolio import paths
from qubo_portfolio.data import index

COLUMNS = ["unit", "level", "kind", "path", "files", "bytes", "tree_sha256", "state", "verified", "read_by", "note"]


def row(path, state="present", **more):
    r = dict.fromkeys(COLUMNS, "")
    r.update(unit=path.replace("/", "."), level=path.split("/")[0], kind="test", path=path, state=state, **more)
    return r


class IndexCase(unittest.TestCase):
    """A temporary data/ folder with one folder unit, one file unit and one unit still to make."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = self.root / "data"
        patch = mock.patch.multiple(paths, DATA=self.data, INDEX=self.data / "INDEX.csv", FILES=self.data / "FILES.csv.gz")
        patch.start()
        self.addCleanup(patch.stop)
        self.put("raw/profiles/a.npy", b"aaaa")
        self.put("raw/profiles/sub/b.json", b"{}")
        self.put("processed/portfolio.json", b"[1, 2, 3]")
        index.write([row("raw/profiles"), row("processed/portfolio.json"), row("raw/start_states", state="to_make")])

    def put(self, path, content, base=None):
        f = (base or self.data) / path
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(content)
        return f

    def run_quiet(self, function, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            result = function(*args)
        return result, out.getvalue()

    def unit(self, name):
        return next(r for r in index.read() if r["unit"] == name)


class TestListing(IndexCase):
    def test_folder_and_file_units(self):
        self.assertEqual([i for i, _ in index.unit_files("raw/profiles")], ["a.npy", "sub/b.json"])
        self.assertEqual([i for i, _ in index.unit_files("processed/portfolio.json")], [""])
        self.assertEqual(index.unit_files("raw/absent"), [])

    def test_a_link_in_data_is_followed(self):
        outside = self.root / "parent" / "pool"
        self.put("x.npy", b"xx", outside)
        self.put("deep/y.npy", b"yyy", outside)
        (self.data / "raw" / "linked").symlink_to(outside)
        self.assertEqual([i for i, _ in index.unit_files("raw/linked")], ["deep/y.npy", "x.npy"])

    def test_a_link_beyond_a_followed_link_is_not(self):
        # links of the folder linked to (a cache folder linked from inside a unit) must not be walked
        outside, cache = self.root / "parent" / "state", self.root / "parent" / "cache"
        self.put("config.json", b"{}", outside)
        self.put("big.npz", b"0" * 100, cache)
        (outside / "cache").symlink_to(cache)
        (outside / "alias.json").symlink_to(outside / "config.json")
        (self.data / "processed" / "state").symlink_to(outside)
        self.assertEqual([i for i, _ in index.unit_files("processed/state")], ["config.json"])

    def test_a_real_folder_of_links_is_followed(self):
        # a unit whose names differ from its source: real folders, links at the leaves
        outside = self.root / "parent" / "live"
        self.put("batches/a|1/energies.npz", b"e1", outside)
        self.put("plan.json", b"{}", outside)
        unit = self.data / "raw" / "live"
        (unit / "batches").mkdir(parents=True)
        (unit / "plan.json").symlink_to(outside / "plan.json")
        (unit / "batches" / "a_1").symlink_to(outside / "batches" / "a|1")
        self.assertEqual([i for i, _ in index.unit_files("raw/live")], ["batches/a_1/energies.npz", "plan.json"])


class TestHashes(unittest.TestCase):
    def test_tree_hash_ignores_order_and_sees_every_change(self):
        pairs = [("a", "1"), ("b", "2")]
        self.assertEqual(index.tree_hash(pairs), index.tree_hash(pairs[::-1]))
        self.assertNotEqual(index.tree_hash(pairs), index.tree_hash([("a", "1"), ("b", "3")]))
        self.assertNotEqual(index.tree_hash(pairs), index.tree_hash([("a", "1"), ("c", "2")]))
        self.assertNotEqual(index.tree_hash(pairs), index.tree_hash([("a", "1")]))

    def test_sha256_of_a_file(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "f"
            f.write_bytes(b"abc")
            self.assertEqual(index.sha256(f), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")

    def test_human_sizes(self):
        self.assertEqual([index.human(n) for n in (0, 999, 1500, 2_500_000, 3_000_000_000, 4_000_000_000_000)],
                         ["0 B", "999 B", "1.5 kB", "2.5 MB", "3.0 GB", "4000.0 GB"])


class TestBuild(IndexCase):
    def test_counts_sizes_hashes_and_file_list(self):
        self.run_quiet(index.build, [])
        folder, single, absent = self.unit("raw.profiles"), self.unit("processed.portfolio.json"), self.unit("raw.start_states")
        self.assertEqual((folder["files"], folder["bytes"]), ("2", "6"))
        self.assertEqual((single["files"], single["bytes"]), ("1", "9"))
        self.assertEqual((absent["files"], absent["tree_sha256"]), ("", ""))
        listed = {f["path"]: f for f in index.read_files()}
        self.assertEqual(sorted(listed), ["processed/portfolio.json", "raw/profiles/a.npy", "raw/profiles/sub/b.json"])
        self.assertEqual(listed["raw/profiles/a.npy"]["sha256"], index.sha256(self.data / "raw/profiles/a.npy"))
        expected = index.tree_hash([("a.npy", listed["raw/profiles/a.npy"]["sha256"]), ("sub/b.json", listed["raw/profiles/sub/b.json"]["sha256"])])
        self.assertEqual(folder["tree_sha256"], expected)

    def test_one_unit_keeps_the_others(self):
        self.run_quiet(index.build, [])
        before = self.unit("processed.portfolio.json")["tree_sha256"]
        self.put("raw/profiles/c.npy", b"c")
        self.run_quiet(index.build, ["raw.profiles"])
        self.assertEqual(self.unit("raw.profiles")["files"], "3")
        self.assertEqual(self.unit("processed.portfolio.json")["tree_sha256"], before)
        self.assertEqual(len(index.read_files()), 4)

    def test_refuses_an_empty_or_unknown_unit(self):
        index.write([row("raw/nothing_here")])
        with self.assertRaises(SystemExit):
            self.run_quiet(index.build, [])
        with self.assertRaises(SystemExit):
            self.run_quiet(index.build, ["no.such.unit"])
        with self.assertRaises(SystemExit):   # a unit still to make has no files to build from
            index.write([row("raw/start_states", state="to_make")]) or self.run_quiet(index.build, ["raw.start_states"])


class TestVerify(IndexCase):
    def setUp(self):
        super().setUp()
        self.run_quiet(index.build, [])

    def check(self, full=False, units=()):
        return self.run_quiet(index.verify, list(units), full)

    def test_passes_and_records_it(self):
        bad, out = self.check(full=True)
        self.assertEqual(bad, 0)
        self.assertIn("2 of 2 units verified (hashes)", out)
        self.assertTrue(self.unit("raw.profiles")["verified"].endswith(" hash"))
        self.assertEqual(self.unit("raw.start_states")["verified"], "")
        stamp = self.unit("raw.profiles")["verified"]
        bad, out = self.check()                                   # a later size check keeps the hash check's stamp
        self.assertEqual(self.unit("raw.profiles")["verified"], stamp)

    def test_a_size_check_stamps_a_unit_never_hashed(self):
        bad, out = self.check()
        self.assertEqual(bad, 0)
        self.assertTrue(self.unit("raw.profiles")["verified"].endswith(" size"))

    def test_missing_file(self):
        (self.data / "raw/profiles/a.npy").unlink()
        bad, out = self.check()
        self.assertEqual(bad, 1)
        self.assertIn("FAIL raw.profiles: 1 missing (e.g. raw/profiles/a.npy)", out)
        self.assertEqual(self.unit("raw.profiles")["verified"], "")
        self.assertNotEqual(self.unit("processed.portfolio.json")["verified"], "")

    def test_unexpected_file(self):
        self.put("raw/profiles/new.npy", b"n")
        bad, out = self.check()
        self.assertEqual(bad, 1)
        self.assertIn("1 unexpected (e.g. raw/profiles/new.npy)", out)

    def test_another_size(self):
        self.put("raw/profiles/a.npy", b"aaaaa")
        bad, out = self.check()
        self.assertEqual(bad, 1)
        self.assertIn("1 with another size", out)

    def test_same_size_other_content_needs_the_hash(self):
        self.put("processed/portfolio.json", b"[1, 2, 4]")
        self.assertEqual(self.check()[0], 0)
        bad, out = self.check(full=True)
        self.assertEqual(bad, 1)
        self.assertIn("FAIL processed.portfolio.json: 1 with another hash", out)

    def test_a_failure_clears_an_earlier_verification(self):
        self.check(full=True)
        self.put("processed/portfolio.json", b"[1, 2, 4]")
        self.check(full=True)
        self.assertEqual(self.unit("processed.portfolio.json")["verified"], "")

    def test_one_unit_only(self):
        (self.data / "raw/profiles/a.npy").unlink()
        bad, out = self.check(units=["processed.portfolio.json"])
        self.assertEqual(bad, 0)
        self.assertIn("1 of 1 units verified", out)

    def test_unit_without_a_file_list(self):
        self.put("results/new/x.csv", b"1")
        index.write(index.read() + [row("results/new")])
        bad, out = self.check()
        self.assertEqual(bad, 1)
        self.assertIn("FAIL results.new: no file list: run build", out)

    def test_a_linked_unit_is_checked_through_the_link(self):
        outside = self.root / "parent" / "pool"
        self.put("x.npy", b"xx", outside)
        (self.data / "raw" / "linked").symlink_to(outside)
        index.write(index.read() + [row("raw/linked")])
        self.run_quiet(index.build, ["raw.linked"])
        self.assertEqual(self.check(full=True)[0], 0)
        (outside / "x.npy").write_bytes(b"xy")   # the target changes behind the link
        bad, out = self.check(full=True)
        self.assertEqual(bad, 1)
        self.assertIn("FAIL raw.linked: 1 with another hash", out)


class TestQueries(IndexCase):
    def setUp(self):
        super().setUp()
        self.run_quiet(index.build, [])

    def test_status_counts_and_names_what_needs_attention(self):
        _, out = self.run_quiet(index.status, index.read())
        self.assertRegex(out, r"raw\s+present\s+1\s+6 B")
        self.assertRegex(out, r"raw\s+to_make\s+1\s+0 B")
        self.assertIn("read by no loader or gate yet: 2 of 2 units", out)
        self.assertIn("not verified: raw.profiles", out)
        self.assertIn("to make: raw.start_states", out)
        self.run_quiet(index.verify, [], True)
        _, out = self.run_quiet(index.status, index.read())
        self.assertNotIn("not verified", out)

    def test_show_exact_then_partial(self):
        _, out = self.run_quiet(index.show, index.read(), "raw.profiles")
        self.assertIn("path         raw/profiles", out)
        self.assertNotIn("portfolio", out)
        _, out = self.run_quiet(index.show, index.read(), "portfolio")
        self.assertIn("processed/portfolio.json", out)
        _, out = self.run_quiet(index.show, index.read(), "nothing")
        self.assertIn("no unit matches", out)

    def test_find(self):
        _, out = self.run_quiet(index.find, index.read(), "raw/")
        self.assertIn("raw/profiles", out)
        self.assertIn("raw/start_states", out)
        self.assertIn("2 unit(s)", out)


if __name__ == "__main__":
    unittest.main()
