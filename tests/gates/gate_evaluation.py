"""Gate of the evaluation core (design note 14, §§1, 3, 8; inventory §5 items 2 and 3).

    .venv/bin/python tests/gates/gate_evaluation.py [--split validation|test] [--no-execution]

A  the run's full-precision tables (RUN/<split>/match) through evaluation.results.run.read_run, the six reproduced methods
   (forest / kNN x water-filling, local search, local search without transfers), references from gap.py:
   A1  batch losses = PE/main batches.csv (forest WF, forest LS; written at full precision), exact
   A2  batch losses at %.8g = numbers/batches.csv.gz; job losses and values at %.10g = numbers/jobs.csv.gz
   A3  validation: cell means and sizes = RUN/selection/cells.csv (the selection's inputs; exact and to 1e-15 relative)
   A4  the export writer: export.batches / export.jobs / export.summary text = the stored lines of these methods
   A5  our execution path (gates A-C: LaunchOrder, simulate.run, the stored profiles and measured timing) gives the same job
       values, hence the same batch losses, exactly (skipped with --no-execution)
   A6  family and pool of every instance = numbers/instances.csv
B  the exported numbers through read_exported, 29 methods, both splits: the tables' own checks (membership, positions, batch =
   worst job at export precision), coverage 7,920 / 8,045 batches per method, summary.csv recomputed at %.6g
C  sim_numbers.txt (test; the paper's statistics on the exported numbers): mean / median / p90 / p99 / 1 - ours/row tables (29
   methods + the single best solver picked on validation), the shares above 1 %, variances, the median paired reduction, the
   contrast lines of the reproduced methods (batch, instance and family intervals, as-run draws), the per-layout WF - LS
   intervals, the cells count, the cluster counts; at printed precision. The same lines from the full-precision tables (A).
D  Figure_08 (panels a-c) and Figure_09 (both starts) of the minimal dataset, at their printed precision; panel (c) and the
   water-filling-start curves also from the full-precision tables
E  as-run intervals of the studies at their printed precision: bootstrap_groupings intervals.csv (25 contrasts x 5 groupings),
   main_table chain.log (BWL, 4,000 draws, one rng), larger_batches summary.txt (BWL after more_jobs' 15 earlier samples)
F  reference values of CONCLUSIONS_PLAN K2 from the S, G, W, L, E rows of the exported numbers (a cross-check of the reader)
"""
import argparse
import ast
import gzip
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from qubo_portfolio import paths  # noqa: E402
from qubo_portfolio.data import datasets  # noqa: E402
from qubo_portfolio.evaluation import export  # noqa: E402
from qubo_portfolio.evaluation.loss import batch_rows, job_loss  # noqa: E402
from qubo_portfolio.evaluation.results import run as runread  # noqa: E402
from qubo_portfolio.evaluation.results.tables import RESULT, agree, wide  # noqa: E402
from qubo_portfolio.evaluation.statistics import bootstrap_as_run as asrun  # noqa: E402
from qubo_portfolio.evaluation.statistics import weighting as wt  # noqa: E402

LAYOUTS = ["cpu_gpu", "cpu_strix", "cpu_fpga", "cpu_gpu_strix", "cpu_gpu_fpga", "cpu_gpu_strix_fpga"]   # sim_numbers.LAYOUT order
DL = [500, 1000, 2000, 3000, 5000]
M = {m: export.METHODS[m].id for m in export.METHODS}
SIX = ["water_filling+forest", "water_filling+knn", "copies+forest", "copies+knn", "copies_no_transfer+forest", "copies_no_transfer+knn"]
OURS, WF, STATIC, GREEDY, EMPTY = "copies+forest", "water_filling+forest", "static_portfolio", "greedy+forest", "copies_from_empty+forest"
ARM = (runread.RUN_ID, "")


class Tally:
    def __init__(self):
        self.n, self.bad, self.first, self.notes = Counter(), Counter(), {}, []

    def check(self, what, ok, where=""):
        self.n[what] += 1
        if not ok:
            self.bad[what] += 1
            self.first.setdefault(what, where)

    def many(self, what, oks, where=lambda i: str(i)):
        oks = np.asarray(oks, bool)
        self.n[what] += len(oks)
        self.bad[what] += int((~oks).sum())
        if (~oks).any():
            self.first.setdefault(what, where(int(np.flatnonzero(~oks)[0])))

    def print(self):
        for w in self.n:
            print(f"  {w:64s} {self.n[w] - self.bad[w]:>8d} / {self.n[w]:<8d}" + (f"  FIRST: {self.first[w]}" if self.bad[w] else ""), flush=True)
        for n in self.notes:
            print("  note:", n)


def arms(names):
    return {m: (runread.RUN_ID, M[m]) for m in names}


def tw(b, split, names):
    """Wide table (layout, deadline_ms, batch) x method of one split."""
    return wide(b[b.split == split], arms(names))


# ---------------------------------------------------------------- A: the run's full-precision tables

def part_a(split, refs, tally, execution):
    b, j, man = runread.read_run(split, refs)
    tally.notes.append(f"A {split}: {len(b)} batch rows, {len(j)} job rows; sources {sorted(man.sources)}")
    tag = export.SPLIT_TAG[split]
    for m in SIX:
        tally.check(f"A  {split}: batches of {m}", (b.policy == M[m]).sum() == {"validation": 7920, "test": 8045}[split])
    main = common.read_csv(paths.EVIDENCE / f"main_table/{split}/batches.csv").set_index(["layout", "budget_ms", "batch"])
    for m, row in ((WF, "forest x water-filling"), (OURS, "forest x copies (selected)")):
        ours = pd.Series(b.loc[b.policy == M[m]].set_index(["layout", "deadline_ms", "batch"])["loss"]).sort_index()
        theirs = main[row].sort_index()
        tally.check(f"A1 {split}: same batches as PE/main ({m})", ours.index.equals(theirs.index))
        tally.many(f"A1 {split}: batch loss = PE/main, exact ({m})", ours.to_numpy() == theirs.to_numpy(), lambda i: str(list(ours.index)[i]))
    with gzip.open(paths.NUMBERS / "batches.csv.gz", "rt") as f:
        stored = {tuple(r.split(",")[:5]): r.split(",")[5] for r in f.read().splitlines()[1:] if r.startswith(tag + ",")}
    xb = export.batches(b)
    keys = list(zip(xb.split, xb.method, xb.layout, (f"{x:g}" for x in xb.deadline_s), xb.batch.astype(str)))
    tally.many(f"A2 {split}: batch loss %.8g = numbers/batches.csv.gz", [stored.get(k) == f"{x:.8g}" for k, x in zip(keys, xb.loss)],
               lambda i: f"{keys[i]}: {xb.loss.iloc[i]!r} vs {stored.get(keys[i])}")
    with gzip.open(paths.NUMBERS / "jobs.csv.gz", "rt") as f:
        lines = [r for r in f.read().splitlines()[1:] if r.startswith(tag + ",") and r.split(",")[1] in SIX]
    sj = {tuple(r.split(",")[:6]): r.split(",")[6:] for r in lines}
    xj = export.jobs(j)
    keys = list(zip(xj.split, xj.method, xj.layout, (f"{x:g}" for x in xj.deadline_s), xj.batch.astype(str), xj.instance))
    tally.check(f"A2 {split}: job rows of the six methods = numbers/jobs.csv.gz", set(keys) == set(sj))
    tally.many(f"A2 {split}: job loss and value %.10g = numbers/jobs.csv.gz",
               [sj.get(k) == [f"{x:.10g}", f"{g:.10g}"] for k, x, g in zip(keys, xj.loss, xj.gap)], lambda i: str(keys[i]))
    # A4: the writer reproduces the stored text of these rows
    text = export.text(xb, "batches").splitlines()[1:]
    with gzip.open(paths.NUMBERS / "batches.csv.gz", "rt") as f:
        want = [r for r in f.read().splitlines()[1:] if r.startswith(tag + ",") and r.split(",")[1] in SIX]
    tally.check(f"A4 {split}: export.batches text = stored lines, in order", text == want)
    def batch_of(line):
        _, method, layout, deadline, batch = line.split(",")[:5]
        return method, layout, float(deadline), int(batch)
    tally.check(f"A4 {split}: export.jobs text = stored lines, in the stored order within every batch", export.text(xj, "jobs").splitlines()[1:] == sorted(lines, key=batch_of))
    summ = common.read_csv(paths.NUMBERS / "summary.csv", dtype=str)
    mine = export.text(export.summary(b), "summary").splitlines()[1:]
    want = {",".join(r) for r in summ[(summ.split == tag) & summ.method.isin(SIX)].itertuples(index=False)}
    tally.check(f"A4 {split}: export.summary text = summary.csv lines of the six", set(mine) == want)
    if split == "validation":
        cells = common.read_csv(paths.RUN / "selection/cells.csv")
        for m in SIX:
            p = export.METHODS[m]
            run_name = {"forest": "et_q_plain", "knn": "knn_euclid"}[p.predictor]
            pol = "minmax_wf" if p.planner == "water_filling" else ("cp_Et" if p.transfers == "yes" else "cp_E")
            c = cells[(cells.model == run_name) & (cells.policy == pol)].set_index(["layout", "budget_ms"]).sort_index()
            x = b[b.policy == M[m]].groupby(["layout", "deadline_ms"]).loss.agg(["mean", "size"]).sort_index()
            tally.check(f"A3 validation: cells and sizes = selection/cells.csv ({m})", c.index.equals(x.index) and (c["size"].to_numpy() == x["size"].to_numpy()).all())
            tally.many(f"A3 validation: cell mean = selection/cells.csv, exact ({m})", c["mean"].to_numpy() == x["mean"].to_numpy())
            tally.many(f"A3 validation: cell mean = selection/cells.csv, 1e-15 relative ({m})",
                       np.abs(c["mean"].to_numpy() - x["mean"].to_numpy()) <= 1e-15 * np.abs(c["mean"].to_numpy()))
    inst = common.read_csv(paths.NUMBERS / "instances.csv").set_index("instance")
    fam = j.drop_duplicates("instance").set_index("instance")
    tally.many(f"A6 {split}: family, pool = numbers/instances.csv",
               (fam.family == inst.family.reindex(fam.index)).to_numpy() & (fam.pool == inst.pool.reindex(fam.index).map(runread.POOLS)).to_numpy())
    if execution:
        execute(split, refs, b, j, tally)
    return b, j


def execute(split, refs, b, j, tally):
    """A5: values from our execution path -> job losses -> batch losses; equal to those from the stored values."""
    from qubo_portfolio.execution import simulate
    from qubo_portfolio.scheduling.problem import Call, plan_of
    from qubo_portfolio.scheduling.sequencing import LaunchOrder
    t0 = time.perf_counter()
    run, truth, folder = common.Run(split), None, common.RUN / split / "match"
    truth = common.Truth(run)
    values = {}

    def go(key, batch, lists, order):
        executed = simulate.run(LaunchOrder().schedule(plan_of(lists), batch), batch, run.measured(batch))
        for job, v in simulate.values(executed, batch, truth.reader(batch, order)).items():
            values[(*key, job)] = v
    C = common.read_csv(folder / "copies_calls.csv.gz")
    Bt = common.read_csv(folder / "copies_batches.csv")
    Bt = Bt[(Bt.arm == common.ARRIVAL) & (Bt.budget_ms >= 500)].set_index(["model", "policy", "layout", "budget_ms", "batch"]).plan_budget_ms
    calls = {}
    for r in C[C.budget_ms >= 500].itertuples():
        calls.setdefault((r.model, r.policy, r.layout, int(r.budget_ms), int(r.batch)), {})[r.instance] = [Call(int(d), c, int(N)) for d, c, N, _ in json.loads(r.calls)]
    for key, lists in calls.items():
        if key[:2] in (("et_q_plain", "cp_Et"), ("knn_euclid", "cp_Et"), ("et_q_plain", "cp_E"), ("knn_euclid", "cp_E")):
            go(key, run.batch(key[2], key[3], key[4], Bt[key]), lists, "gap_first")
    J = common.read_csv(folder / "jobs.csv.gz", usecols=["arm", "model", "policy", "layout", "budget_ms", "batch", "instance", "slot", "configuration", "N_plan"])
    J = J[(J.arm == common.ARRIVAL) & (J.policy == "minmax_wf") & J.model.isin(["et_q_plain", "knn_euclid"]) & (J.budget_ms >= 500)]
    for (model, policy, layout, B, bi), g in J.groupby(["model", "policy", "layout", "budget_ms", "batch"], sort=True):
        Bp = run.planning_ms(B, model, policy, layout, int(bi))
        go((model, policy, layout, int(B), int(bi)), run.batch(layout, B, int(bi), Bp),
           {r.instance: [Call(int(r.slot), r.configuration, int(r.N_plan))] for r in g.itertuples()}, "energy_first")
    name = {M[m]: m for m in SIX}
    run_of = {"forest": "et_q_plain", "knn": "knn_euclid"}
    keys = []
    for p, lay, B, bi, inst in zip(j.policy, j.layout, j.deadline_ms, j.batch, j.instance):
        q = export.METHODS[name[p]]
        keys.append((run_of[q.predictor], "minmax_wf" if q.planner == "water_filling" else ("cp_Et" if q.transfers == "yes" else "cp_E"), lay, int(B), int(bi), inst))
    ours = j.copy()
    ours["value"] = [values[k] for k in keys]
    ours["loss"] = job_loss(ours.value, ours.best, ours.random)
    tally.many(f"A5 {split}: job value of our execution = stored", ours.value.to_numpy() == j.value.to_numpy(), lambda i: str(keys[i]))
    nb = batch_rows(ours).set_index(RESULT).loss
    ob = b.set_index(RESULT).loss.reindex(nb.index)
    tally.many(f"A5 {split}: batch loss from our execution = from the stored values", nb.to_numpy() == ob.to_numpy())
    tally.notes.append(f"A5 {split}: executed in {time.perf_counter() - t0:.0f} s")


# ---------------------------------------------------------------- B: the exported numbers, 29 methods

def part_b(tally):
    t0 = time.perf_counter()
    b, j, man = runread.read_exported()
    tally.notes.append(f"B: {len(b)} batch rows, {len(j)} job rows read and checked in {time.perf_counter() - t0:.0f} s")
    n = b.groupby(["split", "policy"]).size()
    for (split, policy), k in zip(n.index.to_list(), n.to_numpy()):
        tally.check("B  batches per method and split (7,920 / 8,045)", k == {"validation": 7920, "test": 8045}[split], f"{split} {policy} {k}")
    tally.check("B  29 methods per split", (b.groupby("split").policy.nunique() == 29).all())
    summ = common.read_csv(paths.NUMBERS / "summary.csv", dtype=str)
    want = {",".join(r) for r in summ.itertuples(index=False)}
    mine = export.text(export.summary(b), "summary").splitlines()[1:]
    exact = [x in want for x in mine]
    stored = {tuple(r.split(",")[:4]): r.split(",")[4:7] for r in want}
    near = [all(agree(np.array([float(u)]), np.array([float(v)]), 6)[0] for u, v in zip(x.split(",")[4:7], stored[tuple(x.split(",")[:4])])) for x in mine]
    tally.many("B  summary.csv recomputed from the 8-digit batches, within one unit of %.6g", near, lambda i: mine[i])
    tally.notes.append(f"B  summary.csv: {sum(exact)} of {len(exact)} rows equal as text; the others differ in the 6th digit, "
                       "the paper computed them from unrounded losses: " + "; ".join(x for x, e in zip(mine, exact) if not e))
    return b, j


# ---------------------------------------------------------------- C: sim_numbers.txt

def table_block(lines, title):
    """{row label: [numbers as printed]} of a pandas block printed under `title`."""
    i = lines.index(title)
    out = {}
    for line in lines[i + 3:]:
        m = re.match(r"^(.*?)\s+((?:-?[\d.]+\s+){4}-?[\d.]+)$", line)
        if not m:
            break
        out[m.group(1).strip()] = m.group(2).split()
    return out


def sbs(b):
    """The single best solver per (layout, deadline): the queue with the lowest validation mean batch loss."""
    queues = [m for m in export.METHODS if m.startswith("queue+")]
    v = tw(b, "validation", queues)
    pick = cast(pd.Series, v.groupby(["layout", "deadline_ms"]).mean().idxmin(axis=1))
    t = tw(b, "test", queues)
    return pd.Series([t.at[k, pick[cast(tuple, k)[:2]]] for k in t.index], index=t.index), pick


def worst(j, method, split="test", order="source_order"):
    """Instance of the method's worst job (first in `order`) per observation, indexed (layout, deadline_ms, batch)."""
    x = j[(j.split == split) & (j.policy == M[method])]
    r = batch_rows(x, order).set_index(["layout", "deadline_ms", "batch"]).sort_index()
    return r.worst_instance, r.worst_family


def contrast(T, x, y, t, how, fam, inst, sizes, sel=None):
    d = (T[x] - T[y]).xs(t, level="deadline_ms", drop_level=False)
    if sel is not None:
        d = d[sel.reindex(d.index)]
    mean = d.groupby("layout").mean().mean()
    if how == "batch":
        return mean, *asrun.batch_interval(d, sizes, LAYOUTS)
    return mean, *asrun.cluster_interval(d, (inst if how == "instance" else fam).reindex(d.index), LAYOUTS)


def fmt4(v):
    return f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"


def part_c(b, j, tally, label, full=False):
    lines = paths.SIM_NUMBERS.read_text().splitlines()
    names = list(export.METHODS) if not full else SIX
    T = tw(b, "test", names)
    if not full:
        T["single best solver"], pick = sbs(b)
        tally.check(f"C  {label}: single best solver picks = sim_numbers line 2",
                    "single best solver, chosen on validation: " + pick.str[6:].unstack().rename_axis(index="layout", columns="deadline_s")
                    .rename(columns=lambda c: c / 1000).to_string().replace("\n", " | ") == lines[1])
    inst, _ = worst(j, OURS)
    instances = common.read_csv(paths.NUMBERS / "instances.csv").set_index("instance")
    fam = inst.map(instances.family)
    sizes = {lay: export_size(lay) for lay in LAYOUTS}
    Ms, MED = wt.layout_mean(T), wt.pooled_quantile(T, .5)
    P90, P99 = wt.pooled_quantile(T, .9), wt.pooled_quantile(T, .99)
    red = pd.DataFrame(1 - Ms[OURS].to_numpy()[:, None] / Ms, index=Ms.index, columns=Ms.columns)
    for title, value, d in (("mean", Ms, 4), ("median", MED, 5), ("p90", P90, 4), ("p99", P99, 3), ("1 - ours / row (means)", red, 3)):
        block = table_block(lines, title)
        for name in T.columns:
            if name not in block:
                tally.check(f"C  {label}: row in sim_numbers' {title} table", False, name)
                continue
            mine = [round(float(value.at[t, name]), d) for t in DL]
            tally.check(f"C  {label}: {title} table, {d} decimals", mine == [float(x) for x in block[name]], f"{name}: {mine} vs {block[name]}")
    if not full:
        tally.notes.append(f"C  {label}: oracle rows not evaluated (the every-N oracle is not in the exported numbers)")
    pol = [p for p in (WF, EMPTY, OURS) if p in T]
    i = lines.index("share of batches with loss above 1% (%, equal layout weights)")
    block = {ln.split()[0]: ln.split()[1:] for ln in lines[i + 2:i + 5]}
    share = 100 * wt.share_above(T[pol], 1)
    var = wt.layout_mean(T[pol] ** 2) - Ms[pol] ** 2
    i = lines.index("batch loss variance (equal layout weights)")
    vblock = {ln.split()[0]: ln.split()[1:] for ln in lines[i + 2:i + 5]}
    for p in pol:
        tally.check(f"C  {label}: share above 1 % (3 decimals)", [round(float(share.at[t, p]), 3) for t in DL] == [float(x) for x in block[p]], p)
        tally.check(f"C  {label}: variance (6 decimals)", [round(float(var.at[t, p]), 6) for t in DL] == [float(x) for x in vblock[p]], p)
    if WF in T:
        say = f"variance reduction relative to water-filling (%) {(100 * (1 - var[OURS] / var[WF])).round(3).rename(index=lambda t: t / 1000).to_dict()}"
        tally.check(f"C  {label}: variance reduction line", say in lines, say)
        say = f"median paired reduction from water-filling (pooled batches) {(T[WF] - T[OURS]).groupby('deadline_ms').median().rename(index=lambda t: t / 1000).to_dict()}"
        tally.check(f"C  {label}: median paired reduction line", say in lines, say)
    if not full:
        say_n = f"; families of the clusters {fam.nunique()} ; instances of the clusters {inst.nunique()}"
        tally.check(f"C  {label}: cluster counts (60 families, 435 instances)", any(ln.endswith(say_n) for ln in lines), say_n)
    pairs = [(m, OURS) for m in ("water_filling+knn", WF, "copies+knn") if m in T]
    for x, y in pairs:
        for t in DL:
            r = {h: contrast(T, x, y, t, h, fam, inst, sizes) for h in ("batch", "instance", "family")}
            say = f"{x} - chosen @{t / 1000:g}: " + " ".join(f"{h} {fmt4(v)}" for h, v in r.items())
            tally.check(f"C  {label}: contrast lines X - chosen (batch, instance, family)", say in lines, say)
    for x, y in (("copies+knn", "water_filling+knn"), ("water_filling+knn", WF), ("copies_no_transfer+forest", OURS)):
        for t in DL:
            say = f"{x} - {y} @{t / 1000:g}: " + " ".join(f"{h} {fmt4(contrast(T, x, y, t, h, fam, inst, sizes))}" for h in ("batch", "family"))
            tally.check(f"C  {label}: pair lines (batch, family)", say in lines, say)
    for lay in LAYOUTS:
        for t in DL:
            v = (T[WF] - T[OURS]).loc[(lay, t)].to_numpy()
            lo, hi = asrun.layout_interval(v)
            say = f"{lay} {WF} - chosen @{t / 1000:g}: {v.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"
            tally.check(f"C  {label}: per-layout WF - chosen lines", say in lines, say)
    if not full:
        cl = {m: wt.cells_lower(cast(pd.Series, T[OURS]), cast(pd.Series, T[m])) for m in T if m != OURS}
        want = ast.literal_eval(next(ln for ln in lines if ln.startswith("cells (layout x deadline)")).split(": ", 1)[1])
        tally.check(f"C  {label}: cells where the chosen is lower (every method)", cl == want, str({k: (cl.get(k), v) for k, v in want.items() if cl.get(k) != v}))
    return T, fam, inst


def export_size(layout):
    from qubo_portfolio.evaluation.results.tables import devices
    return devices(layout)


# ---------------------------------------------------------------- D: Figures 8 and 9

def part_d(T, fam, tally, label, full=False):
    f8 = common.read_csv(paths.PAPER_FIGURES / "Figure_08_policy_effects.csv", dtype=str)
    panels = (("c", WF, OURS),) if full else (("a", STATIC, OURS), ("b", GREEDY, WF), ("c", WF, OURS))
    for panel, x, y in panels:
        rows = f8[f8.panel == panel]
        for t, r in zip(DL, rows.itertuples()):
            d = (T[x] - T[y]).xs(t, level="deadline_ms", drop_level=False)
            lo, hi = asrun.cluster_interval(d, fam.reindex(d.index), LAYOUTS)
            mine = [f"{v:.6f}" for v in (d.groupby("layout").mean().mean(), lo, hi)]
            tally.check(f"D  {label}: Figure_08 panel ({panel}) at %.6f", mine == [r.reduction_mean_pp, r.interval_low_pp, r.interval_high_pp],
                        f"{t}: {mine} vs {[r.reduction_mean_pp, r.interval_low_pp, r.interval_high_pp]}")
    f9 = common.read_csv(paths.PAPER_FIGURES / "Figure_09_paired_changes.csv", dtype=str)
    starts = ((OURS, "water-filling start (chosen)"),) if full else ((OURS, "water-filling start (chosen)"), (EMPTY, "empty start"))
    for method, start in starts:
        for t in DL:
            d = T.xs(t, level="deadline_ms", drop_level=False)
            for sign, direction in ((1, "improvement"), (-1, "deterioration")):
                x, y = wt.tail_curve(sign * (d[WF] - d[method]))
                want = f9[(f9.deadline_s == f"{t / 1000:g}") & (f9.start == start) & (f9.direction == direction)]
                mine = [[f"{a:.8g}", f"{c:.8g}"] for a, c in zip(x, y)]
                stored = want[["change_threshold_pp", "share_of_batches_percent"]].values.tolist()
                if not full:
                    tally.check(f"D  {label}: Figure_09 curve at %.8g ({start})", mine == stored, f"{t} {direction}: {len(mine)} vs {len(want)} points")
                    continue
                ok = len(mine) == len(stored) and all(m[1] == s[1] and abs(float(m[0]) - float(s[0])) <= 1e-6 for m, s in zip(mine, stored))
                tally.check(f"D  {label}: Figure_09 curve, shares at %.8g, thresholds to 1e-6 pp ({start})", ok, f"{t} {direction}")


# ---------------------------------------------------------------- E: the studies' as-run intervals

def part_e(b, j, T, fam, inst, tally):
    g = common.read_csv(paths.STUDIES / "bootstrap_groupings/intervals.csv", dtype={"mean": str, "lo": str, "hi": str})
    o = j[(j.split == "test") & (j.policy == M[OURS])]
    fams = o.assign(f=o.family).groupby(["layout", "deadline_ms", "batch"]).f.agg(frozenset).reindex(T.index)
    instances = common.read_csv(paths.NUMBERS / "instances.csv").set_index("instance")
    sizes = {lay: export_size(lay) for lay in LAYOUTS}
    comparator = {m: worst(j, m)[0].map(instances.family) for m in set(g.row)}
    for r in g.itertuples():
        t = int(round(float(r.deadline_s) * 1000))
        d = (T[r.row] - T[OURS]).xs(t, level="deadline_ms", drop_level=False)
        how = r.grouping
        if how.startswith("batches"):
            lo, hi = asrun.batch_interval(d, sizes, LAYOUTS)
        elif how.startswith("every family"):
            lo, hi = asrun.any_family_interval(d, list(fams.reindex(d.index)), LAYOUTS)
        else:
            c = inst if how.startswith("instance") else (fam if "chosen" in how else comparator[r.row])
            lo, hi = asrun.cluster_interval(d, c.reindex(d.index), LAYOUTS)
        mine = [f"{v:.6f}" for v in (d.groupby("layout").mean().mean(), lo, hi)]
        tally.check("E  bootstrap_groupings intervals.csv (%.6f)", mine == [r.mean, r.lo, r.hi], f"{r.row} {t} {how}: {mine} vs {[r.mean, r.lo, r.hi]}")
    for split in ("test",):
        main = common.read_csv(paths.EVIDENCE / f"main_table/{split}/batches.csv").set_index(["layout", "budget_ms", "batch"])
        rows = list(main.columns)
        cells = [[(x[r] - x[rows[-1]]).to_numpy() for _, x in gb.groupby("layout")] for r in rows[:-1] for _, gb in main.groupby("budget_ms")]
        got = asrun.sequential_intervals(cells, np.random.default_rng(0), 4000)
        log = (paths.EVIDENCE / f"main_table/{split}/chain.log").read_text()
        block = log[log.rindex("difference to the selected pair"):]
        for k, r in enumerate(rows[:-1]):
            line = next(ln for ln in block.splitlines() if ln.startswith(f"  {r}: "))
            for i, B in enumerate(DL):
                ds = cells[k * len(DL) + i]
                lo, hi = got[k * len(DL) + i]
                s = f"{B / 1000:g} s {np.mean([e.mean() for e in ds]):+.3f} [{lo:+.3f}, {hi:+.3f}]"
                tally.check("E  main_table chain.log intervals (BWL, 4,000, one rng)", s in line, f"{r} {s}")
    for split, sizes in (("test", (333, 222, 166)), ("validation", (328, 218, 164))):
        W = common.read_csv(paths.EVIDENCE / f"larger_batches/{split}/batches.csv").set_index(["layout", "budget_ms", "batch"]).sort_index()
        rows = list(W.columns)
        cells = [[(x[r] - x[rows[-1]]).to_numpy() for _, x in gb.groupby("layout")] for r in rows[:-1] for _, gb in W.groupby("budget_ms")]
        got = asrun.sequential_intervals(cells, asrun.more_jobs_generator(sizes), 4000)
        text = (paths.EVIDENCE / f"larger_batches/{split}/summary.txt").read_text()
        for k, r in enumerate(rows[:-1]):
            line = next(ln for ln in text.splitlines() if ln.startswith(f"  {r}: "))
            for i, B in enumerate(DL):
                lo, hi = got[k * len(DL) + i]
                s = f"{B / 1000:g} s {np.mean([e.mean() for e in cells[k * len(DL) + i]]):+.3f} [{lo:+.3f}, {hi:+.3f}]"
                tally.check(f"E  larger_batches summary.txt intervals ({split}; after 15 earlier samples)", s in line, f"{r} {s}")


# ---------------------------------------------------------------- F: CONCLUSIONS_PLAN K2

K2 = {"S - L": [0.3804, 0.1685, 0.0991, 0.0780, 0.0681], "reduction %": [54.49, 47.11, 42.67, 40.92, 44.35],
      "G - W": [0.0315, 0.0390, 0.1107, 0.0487, 0.0573], "W - L": [0.0370, 0.0460, 0.0421, 0.0402, 0.0422],
      "E - L": [0.0334, 0.0333, 0.0250, 0.0245, 0.0245], "L improves over E >0.1 pp %": [3.56, 3.20, 2.53, 1.83, 2.25],
      "L worsens against E >0.1 pp %": [1.70, 1.98, 1.08, 1.40, 1.13],
      "no transfer - L": [0.0148, 0.0025, 0.0037, 0.0021, 0.0007],
      "S - L without the worst 16 of either": [0.292, 0.145, 0.094, 0.076, 0.061],
      "1x S - L, three layouts": [0.468, 0.168, 0.109, 0.086, 0.072], "2x S - L": [2.501, 0.762, 0.262, 0.254, 0.193]}


K2_ERRATA = {("W - L", 2): (0.0420, "the data give 0.042048 (clipped and unclipped alike), sim_numbers.txt prints +0.0420")}


def decimals(x):
    s = f"{x}"
    return len(s.split(".")[1]) if "." in s else 0


def part_f(b, T, fam, tally):
    S, G, W, L, E = (T[m] for m in (STATIC, GREEDY, WF, OURS, EMPTY))
    mean = wt.layout_mean

    def check(name, values, tol_units=0):
        want = list(K2[name])
        for (n, i), (v, why) in K2_ERRATA.items():
            if n == name:
                tally.notes.append(f"F  K2 {name} at {DL[i] / 1000:g} s: CONCLUSIONS_PLAN prints {want[i]}, checked against {v}: {why}")
                want[i] = v
        got = [round(float(v), decimals(w)) for v, w in zip(values, want)]
        ok = all(abs(g - w) <= tol_units * 10 ** -decimals(w) + 1e-12 for g, w in zip(got, want))
        tally.check(f"F  K2 {name}", ok, f"{got} vs {want}")
    check("S - L", mean(S - L))
    check("reduction %", 100 * wt.relative_reduction(mean(L), mean(S)))
    check("G - W", mean(G - W))
    check("W - L", mean(W - L))
    check("E - L", mean(E - L))
    check("L improves over E >0.1 pp %", 100 * wt.share_above(E - L, .1))
    check("L worsens against E >0.1 pp %", 100 * wt.share_above(L - E, .1))
    check("no transfer - L", mean(T["copies_no_transfer+forest"] - L))
    sel = []
    for t in DL:
        w = T.xs(t, level="deadline_ms", drop_level=False)
        n = round(.01 * len(w))
        drop = set(w[STATIC].nlargest(n).index) | set(w[OURS].nlargest(n).index)
        sel.append(pd.Series(~w.index.isin(list(drop)), index=w.index))
    keep = pd.concat(sel)
    check("S - L without the worst 16 of either", mean((S - L)[keep]))
    for name, x, y, t, want in (("S - L family interval 0.5 s", STATIC, OURS, 500, (0.215, 0.541)), ("S - L family interval 5 s", STATIC, OURS, 5000, (0.044, 0.094)),
                                ("G - W family interval 0.5 s", GREEDY, WF, 500, (-0.022, 0.073)), ("W - L family interval 0.5 s", WF, OURS, 500, (-0.030, 0.102))):
        d = (T[x] - T[y]).xs(t, level="deadline_ms", drop_level=False)
        got = tuple(round(v, 3) for v in asrun.cluster_interval(d, fam.reindex(d.index), LAYOUTS))
        tally.check(f"F  K2 {name}", got == want, f"{got} vs {want}")
    v = {m: wt.moments(T[m]).sd for m in (WF, EMPTY, OURS)}
    for other, lo_hi in ((EMPTY, (15, 55)), (WF, (4, 31))):
        r = 100 * (1 - v[OURS] / v[other])
        tally.check(f"F  K2 SD of L lower than {other} by {lo_hi[0]}-{lo_hi[1]} %", (round(r.min()), round(r.max())) == lo_hi, str(r.round(2).tolist()))
    tally.check("F  K2 pooled median W - L zero at every deadline", (wt.pooled_quantile(W - L, .5) == 0).all())
    p99 = wt.pooled_quantile(T[[WF, OURS]], .99).loc[5000]
    tally.check("F  K2 p99 at 5 s 1.365 -> 0.887", (round(p99[WF], 3), round(p99[OURS], 3)) == (1.365, 0.887), str(p99.round(4).tolist()))
    top = 100 * wt.worst_share(L)
    tally.check("F  K2 worst 16 hold 17.7-22.5 % of L's pooled loss", (round(top.min(), 1), round(top.max(), 1)) == (17.7, 22.5), str(top.round(2).tolist()))
    tally.check("F  K2 L at 0.5 s: 0.318 LW, 0.311 pooled", (round(mean(L).loc[500], 3), round(L.xs(500, level="deadline_ms").mean(), 3)) == (0.318, 0.311))
    tally.check("F  K2 L lower than E in 26/30 cells", wt.cells_lower(L, E) == 26)
    tally.check("F  K2 forest LS below kNN LS at all five deadlines", (mean(L) < mean(T["copies+knn"])).all())
    for t, (a, c) in zip((1000,), ((11.62, 11.97),)):
        d = T.xs(t, level="deadline_ms", drop_level=False)
        got = (round(100 * float(wt.share_above(d[WF] - d[OURS], .1).iloc[0]), 2), round(100 * float(wt.share_above(d[WF] - d[EMPTY], .1).iloc[0]), 2))
        tally.check("F  K2 at 1 s improvement over W: L 11.62 %, E 11.97 %", got == (a, c), str(got))
        got = (round(100 * float(wt.share_above(d[OURS] - d[WF], .1).iloc[0]), 2), round(100 * float(wt.share_above(d[EMPTY] - d[WF], .1).iloc[0]), 2))
        tally.check("F  K2 at 1 s deterioration against W: L 1.13 %, E 2.25 %", got == (1.13, 2.25), str(got))
    mb = common.read_csv(paths.NUMBERS / "more_jobs_batches.csv")
    mb = mb[mb.split == "test"].assign(deadline_ms=lambda x: (x.deadline_s * 1000).round().astype(int))
    two = mb.pivot(index=["layout", "deadline_ms", "batch"], columns="method", values="loss")
    three = T[T.index.get_level_values("layout").isin(["cpu_gpu", "cpu_gpu_strix", "cpu_gpu_strix_fpga"])]
    check("1x S - L, three layouts", mean(three[STATIC] - three[OURS]))
    check("2x S - L", mean(two[STATIC] - two[OURS]))
    w2 = mean(two[[WF, OURS]]).loc[500]
    tally.check("F  K2 2x at 0.5 s: W 0.793 vs L 0.886", (round(w2[WF], 3), round(w2[OURS], 3)) == (0.793, 0.886), str(w2.round(4).tolist()))


# ----------------------------------------------------------------

def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--split", choices=list(common.SPLITS), action="append")
    a.add_argument("--no-execution", action="store_true", help="skip A5 (our execution path)")
    args = a.parse_args()
    t0 = time.perf_counter()
    tally = Tally()
    full = {}
    for split in args.split or list(common.SPLITS):
        names = (common.RUN / split / "instances.txt").read_text().split()
        master = datasets.instances()
        refs = common.references(SimpleNamespace(names=names, pool={n: master[n]["pool"] for n in names}))
        full[split] = part_a(split, refs, tally, not args.no_execution)
        print(f"A {split}: {time.perf_counter() - t0:.0f} s", flush=True)
    b, j = part_b(tally)
    T, fam, inst = part_c(b, j, tally, "exported")
    if "test" in full:
        fb, fj = full["test"]
        Tf, famf, _ = part_c(fb, fj, tally, "full precision", full=True)
        part_d(Tf, famf, tally, "full precision", full=True)
    part_d(T, fam, tally, "exported")
    part_e(b, j, T, fam, inst, tally)
    part_f(b, T, fam, tally)
    tally.print()
    failed = any(tally.bad.values())
    print(f"{time.perf_counter() - t0:.0f} s")
    print("GATE EVALUATION", "FAIL" if failed else "PASS")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
