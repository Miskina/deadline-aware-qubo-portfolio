"""The result tables on constructed inputs: identity, coverage and pairing checks, missing values, full-precision writing, the
export names; and the readers' refusals on the stored run (skipped without the data)."""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qubo_portfolio import paths  # noqa: E402
from qubo_portfolio.evaluation import export, loss  # noqa: E402
from qubo_portfolio.evaluation.results import run, tables, write  # noqa: E402
from qubo_portfolio.evaluation.results.tables import Policy, TableError  # noqa: E402

WF, LS = Policy("water_filling", "forest").id, Policy("local_search", "forest", "water_filling", "yes").id


def job_rows(spec, policy=WF, run_id="r", split="test"):
    """spec: [(layout, deadline_ms, batch, [(instance, family, loss %), ...])]; g* = 0, g_rand = 1, so value = loss / 100."""
    rows = []
    for layout, ms, b, jobs in spec:
        for p, (inst, fam, x) in enumerate(jobs):
            rows.append(dict(study="s", protocol="p", split=split, workload=len(jobs) // tables.devices(layout), layout=layout,
                             deadline_ms=ms, batch=b, run=run_id, policy=policy, position=p, instance=inst, pool="mqlib", family=fam,
                             value=x / 100, best=0.0, random=1.0, loss=x, source="fixture", precision=0, source_order=p))
    return tables.frame(pd.DataFrame(rows), "job")


def batch_of(j):
    b = loss.batch_rows(j)
    b["source"], b["precision"] = "fixture", 0
    return tables.frame(b.drop(columns="worst_instance"), "batch")


SPEC = [("cpu_gpu", 500, 0, [("a", "f1", 0.2), ("b", "f2", 0.5)]),
        ("cpu_gpu", 500, 1, [("c", "f1", 0.0), ("d", "f3", 1.5)]),
        ("cpu_gpu_strix", 500, 0, [("a", "f1", 0.1), ("b", "f2", 0.1), ("e", "f3", -0.01)]),
        ("cpu_gpu", 1000, 0, [("a", "f1", 0.0), ("b", "f2", 0.0)])]


class Identity(unittest.TestCase):
    def setUp(self):
        self.j = job_rows(SPEC)
        self.b = batch_of(self.j)

    def test_good_tables_pass(self):
        tables.check_tables(self.b, self.j)
        self.assertEqual(sorted(self.b.jobs), ["a|b", "a|b", "a|b|e", "c|d"])
        self.assertEqual(list(self.b.workload), [1, 1, 1, 1])

    def test_missing_is_not_zero(self):
        self.assertTrue(self.b.calls.isna().all() and self.b.fallbacks.isna().all() and self.b.max_regret.isna().all())
        self.assertTrue(self.j.regret.isna().all())
        j = self.j.copy()
        j["planned_calls"] = pd.array([1, 0, 2, 1, 1, 1, 1, 1, 1], dtype="Int64")
        b = batch_of(j)
        self.assertEqual(int(b.calls.iloc[0]), 1)
        j.loc[0, "planned_calls"] = pd.NA
        self.assertTrue(pd.isna(batch_of(j).calls.iloc[0]))

    def test_duplicate_row_rejected(self):
        with self.assertRaises(TableError):
            tables.check_tables(self.b, pd.concat([self.j, self.j.iloc[[3]]], ignore_index=True))
        with self.assertRaises(TableError):
            tables.check_tables(pd.concat([self.b, self.b.iloc[[0]]], ignore_index=True), self.j)

    def test_dropped_job_rejected(self):
        with self.assertRaises(TableError):
            tables.check_tables(self.b, self.j.drop(index=1))
        with self.assertRaises(TableError):
            tables.check_tables(self.b, self.j.drop(index=0))

    def test_swapped_batches_rejected(self):
        b = self.b.copy()
        i, k = b.index[(b.layout == "cpu_gpu") & (b.deadline_ms == 500)]
        b.loc[[i, k], "jobs"] = b.loc[[k, i], "jobs"].to_numpy()
        with self.assertRaises(TableError):
            tables.check_tables(b, self.j)

    def test_batch_loss_must_be_worst_job(self):
        b = self.b.copy()
        b.loc[0, "loss"] += 1e-15
        with self.assertRaises(TableError):
            tables.check_tables(b, self.j)

    def test_membership_one_per_observation(self):
        other = job_rows([("cpu_gpu", 500, 0, [("b", "f2", 0.5), ("a", "f1", 0.2)])], policy=LS)
        b = pd.concat([self.b, batch_of(other)], ignore_index=True)
        with self.assertRaises(TableError):
            tables.check_batches(b)

    def test_workload_and_split(self):
        b = self.b.copy()
        b.loc[0, "workload"] = 2
        with self.assertRaises(TableError):
            tables.check_batches(b)
        b = self.b.copy()
        b.loc[0, "split"] = "valid"
        with self.assertRaises(TableError):
            tables.check_batches(b)
        self.assertEqual(tables.split_name("valid"), "validation")
        self.assertEqual(tables.workload(8, "cpu_gpu_strix_fpga"), 2)
        with self.assertRaises(TableError):
            tables.workload(5, "cpu_gpu")

    def test_deadlines(self):
        self.assertEqual(list(tables.deadline_ms([0.5, 1, 2.0, 3, 5])), [500, 1000, 2000, 3000, 5000])
        with self.assertRaises(TableError):
            tables.deadline_ms([0.0005])

    def test_shuffled_rows_restored_by_position(self):
        shuffled = self.j.sample(frac=1, random_state=3).reset_index(drop=True)
        a = batch_of(self.j).sort_values(tables.RESULT).reset_index(drop=True)
        c = batch_of(shuffled).sort_values(tables.RESULT).reset_index(drop=True)
        pd.testing.assert_frame_equal(a, c)

    def test_agree(self):
        self.assertTrue(tables.agree(np.array([0.1234567891]), np.array([0.12345679]), 8)[0])
        self.assertFalse(tables.agree(np.array([0.1234567]), np.array([0.12345679]), 8)[0])
        self.assertFalse(tables.agree(np.array([0.1]), np.array([0.1 + 1e-17 + 2e-17]), 0)[0])


class Pairing(unittest.TestCase):
    def setUp(self):
        self.jw = job_rows(SPEC)
        self.jl = job_rows([(lay, ms, b, [(i, f, x / 2) for i, f, x in jobs]) for lay, ms, b, jobs in SPEC], policy=LS)
        self.b = pd.concat([batch_of(self.jw), batch_of(self.jl)], ignore_index=True)

    def test_one_to_one(self):
        p = tables.pair(self.b, ("r", WF), ("r", LS))
        self.assertEqual(len(p), 4)
        np.testing.assert_array_equal(p.loss_second.to_numpy(), p.loss_first.to_numpy() / 2)

    def test_self_pair_zero(self):
        p = tables.pair(self.b, ("r", WF), ("r", WF))
        self.assertTrue((p.loss_first - p.loss_second == 0).all())

    def test_missing_observation_rejected(self):
        b = self.b.drop(index=self.b.index[(self.b.policy == LS).to_numpy()].to_list()[0])
        with self.assertRaises(TableError):
            tables.pair(b, ("r", WF), ("r", LS))
        with self.assertRaises(TableError):
            tables.pair(self.b, ("r", WF), ("other run", LS))

    def test_changed_fixed_input_rejected(self):
        b = self.b.copy()
        b.loc[(b.policy == LS) & (b.batch == 1), "planning_ms"] = 400.0
        b.loc[b.policy == WF, "planning_ms"] = 450.0
        with self.assertRaises(TableError):
            tables.pair(b, ("r", WF), ("r", LS), fixed=("jobs", "planning_ms"))

    def test_wide_and_coverage(self):
        w = tables.wide(self.b, {"W": ("r", WF), "L": ("r", LS)})
        self.assertEqual(list(w.index.names), ["layout", "deadline_ms", "batch"])
        self.assertTrue(w.index.is_monotonic_increasing)
        obs = self.b.loc[self.b.policy == WF]
        tables.check_coverage(self.b, [WF, LS], obs)
        with self.assertRaises(TableError):
            tables.check_coverage(self.b, [WF, LS], obs.iloc[:3])
        with self.assertRaises(TableError):
            tables.check_coverage(self.b, [WF], obs)
        with self.assertRaises(TableError):
            tables.wide(self.b.drop(index=0), {"W": ("r", WF), "L": ("r", LS)})

    def test_wide_refuses_arms_of_different_populations(self):
        for column, other in (("split", "validation"), ("study", "other"), ("protocol", "other")):
            b = self.b.copy()
            b.loc[b.policy == LS, column] = other if (b[column] != other).all() else "test"
            with self.subTest(column), self.assertRaises(TableError):
                tables.wide(b, {"W": ("r", WF), "L": ("r", LS)})


class Writing(unittest.TestCase):
    def test_round_trip_exact(self):
        j = job_rows(SPEC)
        j.loc[0, "value"] = 0.1 + 0.2
        j.loc[1, "loss"] = -2.1e-13
        j.loc[1, "value"] = j.loc[1, "loss"] / 100
        j["planned_calls"] = pd.array([1, 2, pd.NA, 1, 1, 1, 0, 1, 1], dtype="Int64")
        j["fallback"] = pd.array([False, True, pd.NA, False, False, False, False, False, False], dtype="boolean")
        b = batch_of(j)
        manifest = tables.Manifest("r", "s", "p", {"x": "0"}, {"x": 0}, [], [WF], 4, {"seed": 0})
        with tempfile.TemporaryDirectory() as d:
            write.write(Path(d) / "t", b, j, manifest)
            b2, j2, m2 = write.read(Path(d) / "t")
            with self.assertRaises(FileExistsError):
                write.write(Path(d) / "t", b, j, manifest)
            pd.testing.assert_frame_equal(b, b2)
            pd.testing.assert_frame_equal(j, j2)
            self.assertEqual(m2, manifest)
            self.assertEqual(j2.value[0], 0.1 + 0.2)
            self.assertTrue(pd.isna(j2.planned_calls[2]) and j2.planned_calls[6] == 0)
            path = Path(d) / "t" / "jobs.csv.gz"
            raw = bytearray(path.read_bytes())
            raw[-1] ^= 0xFF
            path.write_bytes(bytes(raw))
            with self.assertRaises(TableError):
                write.read(Path(d) / "t")


class Names(unittest.TestCase):
    def test_methods(self):
        self.assertEqual(len(export.METHODS), 29)
        self.assertEqual(len({p.id for p in export.METHODS.values()}), 29)
        for m, p in export.METHODS.items():
            self.assertEqual(Policy.parse(p.id), p)
            self.assertEqual(export.method(p.id), m)
        self.assertEqual(export.run_policy("et_q_plain", "cp_Et"), export.ALIASES["L"])
        self.assertEqual(export.run_policy("et_q_plain", "minmax_wf"), export.ALIASES["W"])
        self.assertEqual(export.run_policy("single_SA", "queue"), export.METHODS["queue+SA"])
        self.assertNotEqual(export.run_policy("knn_euclid", "cp_E"), export.run_policy("knn_euclid", "cp_Et"))
        with self.assertRaises(TableError):
            export.run_policy("et_q_plain", "cp_E_drop")

    def test_export_text_precisions(self):
        j = job_rows(SPEC)
        j["split"], j["study"] = "test", "main"
        b = batch_of(j)
        text = export.text(export.batches(b), "batches").splitlines()
        self.assertEqual(text[0], "split,method,layout,deadline_s,batch,loss")
        self.assertIn("test,water_filling+forest,cpu_gpu,1,0,0", text)
        self.assertIn("test,water_filling+forest,cpu_gpu_strix,0.5,0,0.1", text)


DATA = paths.RESULTS / "live_readings/2026-12-17/test/batches.csv"


@unittest.skipUnless(DATA.exists(), "needs the stored run (data/results)")
class Readers(unittest.TestCase):
    def test_live_on_clock_and_substitution(self):
        b, _, m = run.read_live("test", "on_clock")
        self.assertEqual(int((b.run == "live_2026-12-17").sum()), 325)
        self.assertEqual(set(b.policy), {export.ALIASES["L"].id})
        with tempfile.TemporaryDirectory() as d:
            for name in ("batches.csv", "jobs.csv.gz"):
                target = Path(d) / "results/live_readings/2026-12-17/test" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(paths.RESULTS / "live_readings/2026-12-16/test" / name, target)
            shutil.copytree(paths.PROCESSED / "performance_models/build/tables", Path(d) / "processed/performance_models/build/tables")
            with self.assertRaisesRegex(TableError, "not the recorded"):
                run.read_live("test", "on_clock", data=Path(d))

    def test_placement_refuses_foreign_and_missing_jobs(self):
        pos = run.positions()
        two = pos[(pos.split == "test") & (pos["size"] == 2) & pos.batch.isin([0, 1])]
        base = pd.DataFrame({"split": "test", "run_key": "x", "layout": "cpu_gpu", "deadline_ms": 500, "batch": two.batch.to_numpy(),
                             "instance": two.instance.to_numpy()})
        placed = run._placed(base)
        self.assertEqual(list(placed.position), list(two.position))
        swapped = base.assign(batch=1 - base.batch)
        with self.assertRaises(TableError):
            run._placed(swapped)
        with self.assertRaises(TableError):
            run._placed(base.iloc[1:])
        with self.assertRaises(TableError):
            run._placed(pd.concat([base, base.iloc[[0]]]))

    def test_unknown_hash_refused(self):
        with self.assertRaisesRegex(TableError, "no recorded hash"):
            run.read_live("test", "on_clock", hashes={})


if __name__ == "__main__":
    unittest.main()
