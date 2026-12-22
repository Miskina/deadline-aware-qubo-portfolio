"""Data set descriptions on constructed files: the master list, the three payloads, the refusals, the file lists, the check."""
import contextlib
import io
import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from qubo_portfolio import paths
from qubo_portfolio.data import archives, datasets, index, layout

MASTER = [
    {"name": "a", "pool": "mqlib", "n": 100, "family": "f", "split": "train"},
    {"name": "b", "pool": "mqlib", "n": 30, "family": "f", "split": "validation", "duplicate_group": 3},
    {"name": "c", "pool": "generated", "n": 60, "family": "er", "split": "test"},
    {"name": "d", "pool": "generated", "n": 70, "family": "er", "split": "validation"},
]
COLUMNS = ["unit", "level", "kind", "path", "files", "bytes", "tree_sha256", "state", "verified", "read_by", "note"]


class DatasetCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        patch = mock.patch.multiple(paths, DATASETS=self.root / "datasets", DATA=self.data, INDEX=self.data / "INDEX.csv",
                                    FILES=self.data / "FILES.csv.gz")
        patch.start()
        self.addCleanup(patch.stop)
        paths.DATASETS.mkdir()
        self.put("instances", instances=MASTER)

    def put(self, name, description="a description", stored_name=None, **payload):
        (paths.DATASETS / f"{name}.json").write_text(json.dumps(dict(name=stored_name or name, description=description, **payload)))

    def quiet(self, function, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            result = function(*args)
        return result, out.getvalue()


class TestLoading(DatasetCase):
    def test_master_list(self):
        self.assertEqual(list(datasets.instances()), ["a", "b", "c", "d"])
        self.assertEqual(datasets.names("instances"), ["a", "b", "c", "d"])
        self.assertEqual(datasets.split("instances", "validation"), ["b", "d"])
        self.assertEqual(datasets.instances()["b"]["duplicate_group"], 3)

    def test_list_of_instances(self):
        self.put("paper", instances=["c", "a", "d"])
        self.assertEqual(datasets.names("paper"), ["c", "a", "d"])
        self.assertEqual(datasets.split("paper", "validation"), ["d"])
        self.assertEqual(datasets.split("paper", "train"), ["a"])

    def test_batches(self):
        batches = [{"split": "validation", "size": 2, "batch": 0, "instances": ["d", "b"]},
                   {"split": "test", "size": 1, "batch": 0, "instances": ["c"]}]
        self.put("batches", batches=batches)
        self.assertEqual(datasets.batches("batches"), batches)
        self.assertEqual(datasets.names("batches"), ["d", "b", "c"])

    def test_sources(self):
        self.put("timing", sources={"SA/CPU": ["raw/timings/x"]}, base_sources={"SA/CPU": ["raw/timings/grid"]})
        self.assertEqual(datasets.sources("timing"), {"SA/CPU": ["raw/timings/x"]})
        self.assertEqual(datasets.names("timing"), [])

    def test_refusals(self):
        cases = {
            "an instance outside the master list": dict(instances=["a", "zz"]),
            "an instance twice": dict(instances=["a", "a"]),
            "a batch member outside the data set": dict(instances=["a", "c"], batches=[{"split": "test", "size": 2, "batch": 0, "instances": ["c", "d"]}]),
            "a batch member outside the master list": dict(batches=[{"split": "test", "size": 1, "batch": 0, "instances": ["zz"]}]),
            "a batch whose size is wrong": dict(batches=[{"split": "test", "size": 3, "batch": 0, "instances": ["c", "d"]}]),
            "a batch with a job twice": dict(batches=[{"split": "test", "size": 2, "batch": 0, "instances": ["c", "c"]}]),
            "a batch with an unknown split": dict(batches=[{"split": "valid", "size": 1, "batch": 0, "instances": ["c"]}]),
            "sources that are not lists": dict(sources={"SA/CPU": "raw/timings/x"}),
        }
        for what, payload in cases.items():
            with self.subTest(what):
                self.put("bad", **payload)
                with self.assertRaises(ValueError):
                    datasets.load("bad")
        with self.assertRaises(ValueError):
            datasets.load("absent")
        self.put("renamed", stored_name="other", instances=["a"])
        with self.assertRaises(ValueError):
            datasets.load("renamed")
        self.put("nodesc", description="", instances=["a"])
        with self.assertRaises(ValueError):
            datasets.load("nodesc")

    def test_bad_master_records(self):
        for broken in ([{"name": "a", "pool": "mqlib", "n": 1, "family": "f"}],                                   # no split
                       [dict(MASTER[0], pool="native_a")], [dict(MASTER[0], split="valid")], [MASTER[0], MASTER[0]]):
            with self.subTest(broken=broken):
                self.put("instances", instances=broken)
                with self.assertRaises(ValueError):
                    datasets.instances()


class TestLayout(unittest.TestCase):
    def test_single_paths(self):
        self.assertEqual(layout.path("profile", "mqlib", "g1", "dsb_fpga"), "raw/profiles/mqlib/dsb_fpga/g1.npy")
        self.assertEqual(layout.path("instance", "mqlib", "g1"), "raw/instances/mqlib/g1.zip")
        self.assertEqual(layout.path("instance", "generated", "nqa_1"), "raw/instances/generated/nqa_1.npz")
        self.assertEqual(layout.path("bounds", "generated"), "processed/bounds/generated.csv")
        self.assertEqual(layout.path("graph_metrics", "mqlib"), "raw/graph_metrics/mqlib.csv")

    def test_one_path_per_algorithm(self):
        found = layout.paths("profile", "generated", "nqa_1")
        self.assertEqual(len(found), len(layout.ALGORITHMS))
        self.assertIn("raw/profiles/generated/tabu/nqa_1.npy", found)


class TestFilesAndCheck(DatasetCase):
    def setUp(self):
        super().setUp()
        self.put("paper", instances=["a", "c"])

    def test_files_by_kind(self):
        self.assertEqual(datasets.files("paper", ["instance"]), ["raw/instances/mqlib/a.zip", "raw/instances/generated/c.npz"])
        self.assertEqual(len(datasets.files("paper", ["profile"])), 2 * len(layout.ALGORITHMS))
        self.assertEqual(datasets.files("paper", ["bounds"]), ["processed/bounds/generated.csv", "processed/bounds/mqlib.csv"])
        everything = datasets.files("paper")
        self.assertEqual(len(everything), len(set(everything)))
        self.assertEqual(len(everything), 2 * (1 + 5 + 5) + 2 * 3)
        with self.assertRaises(ValueError):
            datasets.files("paper", ["no_such_kind"])

    def build_index(self, leave_out=()):
        """A data folder that holds every file `paper` needs except its instance files (a unit still to make) and `leave_out`."""
        units = {}
        for p in datasets.files("paper"):
            if p.startswith("raw/instances/") or p in leave_out:
                continue
            f = self.data / p
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b"x")
            top = "/".join(p.split("/")[:2])
            units[top] = dict(dict.fromkeys(COLUMNS, ""), unit=top.replace("/", "."), level=top.split("/")[0], kind="t", path=top, state="present")
        (self.data / "raw/timings/m1/run/trials").mkdir(parents=True)
        (self.data / "raw/timings/m1/run/trials/t.csv").write_bytes(b"1")
        units["raw/timings"] = dict(dict.fromkeys(COLUMNS, ""), unit="raw.timings", level="raw", kind="t", path="raw/timings", state="present")
        made = dict(dict.fromkeys(COLUMNS, ""), unit="raw.instances", level="raw", kind="t", path="raw/instances", state="to_make")
        index.write([*units.values(), made])
        self.quiet(index.build, [])

    def read_by(self):
        return {r["unit"]: r["read_by"] for r in index.read()}

    def test_check_passes_and_marks_the_units(self):
        self.build_index()
        missing, later, _ = datasets.check("paper")
        self.assertEqual(missing, [])
        self.assertEqual(len(later), 2)                      # the files of a unit still to make: reported, not an error
        marks = self.read_by()
        self.assertEqual(marks["raw.profiles"], "dataset:paper")
        self.assertEqual(marks["raw.timings"], "")
        self.put("other", instances=["a"])
        datasets.check("other")
        datasets.check("paper")
        self.assertEqual(self.read_by()["raw.profiles"], "dataset:other;dataset:paper")

    def test_check_reports_a_file_that_is_not_in_the_index(self):
        self.build_index(leave_out=("raw/profiles/mqlib/tabu/a.npy",))
        missing, _, _ = datasets.check("paper")
        self.assertEqual(missing, ["raw/profiles/mqlib/tabu/a.npy"])

    def test_check_names_the_graphs_the_release_only_lists(self):
        self.build_index(leave_out=("raw/profiles/mqlib/tabu/a.npy",))
        index.write([r for r in index.read() if r["unit"] != "raw.instances"])
        listed = self.data / "EXTERNAL.csv.gz"
        archives.write_rows(listed, [dict(path="raw/instances/mqlib/a.zip", bytes=1, sha256="0")])
        with mock.patch.object(paths, "EXTERNAL", listed):
            missing, _, others = datasets.check("paper")
        self.assertEqual(others, ["raw/instances/mqlib/a.zip"])
        self.assertEqual(sorted(missing), ["raw/instances/generated/c.npz", "raw/profiles/mqlib/tabu/a.npy"])   # ours: still missing

    def test_check_of_sources(self):
        self.build_index()
        self.put("timing", sources={"SA/CPU": ["raw/timings/m1/run/trials"]})
        self.assertEqual(datasets.check("timing"), ([], [], []))
        self.assertEqual(self.read_by()["raw.timings"], "dataset:timing")
        self.put("timing", sources={"SA/CPU": ["raw/timings/m1/other_run"]}, base_sources={"SA/CPU": ["raw/nowhere/grid"]})
        self.assertEqual(datasets.check("timing")[0], ["raw/timings/m1/other_run", "raw/nowhere/grid"])

    def test_describe(self):
        self.put("batches", batches=[{"split": "test", "size": 1, "batch": 0, "instances": ["c"]}])
        _, out = self.quiet(datasets.describe, "batches")
        self.assertIn("1 instances: generated test 1", out)
        self.assertIn("1 batches: test size 1: 1", out)


if __name__ == "__main__":
    unittest.main()
