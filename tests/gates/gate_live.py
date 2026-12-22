"""Gate of the live readings (design note 25), both live runs (16 Dec: four methods, devices started at the charged decision time;
17 Dec: the chosen policy, the decision inside) and both splits, exact unless said otherwise.

    .venv/bin/python tests/gates/gate_live.py

A  from the stored energies and clocks: per call the value and whether it was read, and the stored profile's value at its N; per job
   the value; per batch start, end and lateness = the run's score_*.csv
B  the simulation of every plan from the live start, and both losses = the stored readings (jobs, batches)
C  the readings' means and paired intervals as printed; the 40 cells of the paper's live table; live_decision's loss.csv; the
   live files of results/numbers
"""
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from qubo_portfolio import gap, paths  # noqa: E402
from qubo_portfolio.data import portfolio, profiles  # noqa: E402
from qubo_portfolio.evaluation import live  # noqa: E402
from qubo_portfolio.evaluation.experiment import inputs  # noqa: E402
from qubo_portfolio.evaluation.loss import job_loss  # noqa: E402
from qubo_portfolio.evaluation.results.run import LIVE, LIVE_METHODS  # noqa: E402
from qubo_portfolio.evaluation import export  # noqa: E402
from qubo_portfolio.evaluation.statistics.bootstrap_as_run import sequential_intervals  # noqa: E402
from qubo_portfolio.scheduling.problem import RANK, Batch  # noqa: E402

CHOSEN, KEY = "et_q_plain x cp_Et", ["method", "layout", "budget_ms", "batch"]
TABLE = {   # the paper's live table (sections/06-results.tex, tab:q4): live loss, simulated loss, late %, largest delay %
    "validation": ["0.292 0.282 52.2 7.79", "0.158 0.163 38.9 3.56", "0.118 0.121 24.4 1.41", "0.100 0.103 19.4 1.61", "0.082 0.087 15.0 0.24"],
    "test": ["2.525 1.808 62.8 7.47", "0.182 0.185 53.9 2.64", "0.137 0.135 25.6 0.39", "0.122 0.116 25.0 0.46", "0.097 0.102 16.7 0.19"]}


class Tally:
    def __init__(self):
        self.n, self.good, self.first = Counter(), Counter(), {}

    def many(self, what, a, b, names=None):
        a, b = list(a), list(b)
        ok = [x == y or (x != x and y != y) for x, y in zip(a, b)]
        self.n[what] += max(len(a), len(b))
        self.good[what] += sum(ok)
        if not all(ok):
            i = ok.index(False)
            self.first.setdefault(what, f"{names[i] if names is not None else i}: {a[i]!r} vs {b[i]!r}")


def study(item):
    """One (date, split): the tally's inputs of A and B and the job table."""
    date, split = item
    t = Tally()
    run = common.Run(split)
    folders = sorted(p.parent for p in (paths.RAW / "live" / date / split).glob("*/plan.json"))

    def batch_of(layout, jobs, deadline_ms, planning_ms):
        rows = [run.position[n] for n in jobs]
        return Batch(jobs, run.layouts[layout], tuple(run.configurations), portfolio.accepts(layout), run.F_hat[rows], run.s_hat[rows],
                     run.margins, run.granularity, run.v0[rows], deadline_ms, planning_ms)
    plans = {f: live.read_plan(f, batch_of) for f in folders}
    names = sorted({j for _, sent in plans.values() for b in sent for j in b.batch.jobs})
    bounds = {n: gap.bound(run.pool[n], n) for n in names}
    zero = {n: float(run.v0[run.position[n]]) for n in names}
    refs = {n: inputs._references((run.pool[n], n))[1:] for n in names}
    sets = sorted(set(run.profile_set.values()))
    gaps = {n: {s: profiles.load(run.pool[n], s, n, lowest=RANK).map(lambda E, b=bounds[n]: gap.gap(E, *b)) for s in sets} for n in names}
    jobs, late = [], []
    for f, (method, sent) in plans.items():
        calls = list(live.read_calls(f, sent, bounds))
        c = common.read_csv(f / "score_calls.csv")
        where = [f"{f.name} {x['batch']} {x['job']}" for x in calls]
        t.many("A calls: the same, in order", [(x["batch"], x["job"], x["k"], x["N"]) for x in calls], zip(c.batch, c.job, c.k, c.N))
        t.many("A calls: read", [float(x["read"]) if x["N"] >= 0 else np.nan for x in calls], c.read, where)
        t.many("A calls: live value", [float(x["lowest"][RANK - 1]) if x["N"] >= 0 else np.nan for x in calls], c.live_q01, where)
        t.many("A calls: stored profile's value at N", [float(profiles.at(gaps[x["job"]][run.profile_set[x["configuration"]]], x["N"])[RANK - 1])
                                                    if x["N"] >= 0 else np.nan for x in calls], c.curve_q01, where)
        value = live.live_values(calls, sent, zero)
        s = common.read_csv(f / "score_jobs.csv")
        t.many("A jobs: live value", [value[k] for k in zip(s.batch, s.job)], s.value, list(s.batch))
        e, sb = live.ends(f, sent), common.read_csv(f / "score_batches.csv")
        for x in ("batch", "start_ms", "end_ms", "late_ms"):
            t.many(f"A batches: {x}", e[x], sb[x])
        late.append(e.assign(method=method))
        for b in sent:
            names_ = b.batch.jobs
            sim = live.simulated_values(b, run.measured(b.batch), lambda j, conf, N, js=names_: profiles.at(gaps[js[j]][run.profile_set[conf]], N))
            jobs += [(method, b.layout, b.batch.deadline_ms, b.key, n, value[(b.key, n)], sim[n]) for n in names_]
    J = pd.DataFrame(jobs, columns=pd.Index([*KEY, "instance", "live", "sim"]))
    for x in ("live", "sim"):
        J[f"loss_{x}"] = job_loss(J[x], [refs[n][0] for n in J.instance], [refs[n][1] for n in J.instance])
    want = common.read_csv(paths.LIVE_READINGS / date / split / "jobs.csv.gz")
    t.many("B jobs: the same, in order", J[[*KEY, "instance"]].itertuples(index=False, name=None), want[[*KEY, "instance"]].itertuples(index=False, name=None))
    for x in ("live", "sim", "loss_live", "loss_sim"):
        t.many(f"B jobs: {x}", J[x], want[x], list(J.batch))
    return date, split, t, J, pd.concat(late, ignore_index=True)


def cells(d):
    """{deadline: the layouts' arrays} of a paired difference indexed by (layout, budget_ms, batch)."""
    return [[y.dropna().to_numpy() for _, y in g.groupby("layout")] for _, g in d.groupby("budget_ms")]


def printed_lines(W):
    """The reading's lines of paired differences: live and simulated against the chosen pair, then live minus simulated."""
    U, heads, C = W.unstack("method"), [], []
    for x in ("loss_live", "loss_sim"):
        for m in [c for c in U[x].columns if c != CHOSEN]:
            heads.append(m)
            C.append(cells(U[x][m] - U[x][CHOSEN]))
    for m, g in W.groupby("method"):
        heads.append(m)
        C.append(cells((g.loss_live - g.loss_sim).droplevel("method")))
    got = iter(sequential_intervals([ds for c in C for ds in c], np.random.default_rng(0), 4000))
    B = sorted(W.index.get_level_values("budget_ms").unique())
    return [f"  {m}: " + "; ".join(f"{b / 1000:g} s {np.mean([y.mean() for y in ds]):+.3f} [{lo:+.3f}, {hi:+.3f}]"
                                  for b, ds, (lo, hi) in zip(B, c, got)) for m, c in zip(heads, C)]


def main():
    t0 = time.perf_counter()
    T, results = Tally(), {}
    with ProcessPoolExecutor(min(4, common.WORKERS)) as ex:
        for date, split, t, J, late in ex.map(study, [(d, s) for d in sorted(LIVE.values()) for s in common.SPLITS]):
            T.n.update(t.n)
            T.good.update(t.good)
            T.first = {**t.first, **T.first}
            results[(date, split)] = J, late
    out = {}
    for (date, split), (J, late) in results.items():
        W = J.groupby(KEY)[["loss_live", "loss_sim"]].max()
        want = common.read_csv(paths.LIVE_READINGS / date / split / "batches.csv").set_index(KEY)
        for x in ("loss_live", "loss_sim"):
            T.many(f"B batches: {x}", W[x], want[x].reindex(W.index), list(W.index))
        text = (paths.LIVE_READINGS / date / split / "summary.txt" if date == LIVE["preplanned"] else paths.RAW / "live" / date / split / "reading.txt").read_text()
        lines = text.splitlines()
        T.many("C printed differences and intervals", printed_lines(W), [ln for ln in lines if ln.startswith("  ") and " s " in ln and "[" in ln])
        M = W.groupby(["method", "layout", "budget_ms"]).mean().groupby(["method", "budget_ms"]).mean()
        for m, g in M.groupby("method"):
            line = next(ln for ln in lines if ln.startswith(str(m)))
            T.many("C printed means", [round(x, 3) for x in (*g.loss_live, *g.loss_sim)], map(float, line.removeprefix(str(m)).split()))
        out[(date, split)] = W, M, late
    stored = common.read_csv(paths.LIVE_DECISION / "loss.csv", dtype=str)
    for split, tag in common.SPLITS.items():
        _, M, late = out[(LIVE["on_clock"], split)]
        M, L = M.loc[CHOSEN], live.lateness(late)
        T.many("C the paper's live table, 40 cells", [x for B in M.index for x in (f"{M.loss_live[B]:.3f}", f"{M.loss_sim[B]:.3f}", f"{L.share[B]:.1f}", f"{L.longest[B]:.2f}")],
               " ".join(TABLE[split]).split())
        before = out[(LIVE["preplanned"], split)][1].loc[CHOSEN]
        s = stored[(stored.split == tag) & (stored.batches_used == "all")]
        for column, x in (("loss_live", M.loss_live), ("loss_sim", M.loss_sim), ("loss_live_before", before.loss_live), ("loss_sim_before", before.loss_sim)):
            T.many("C live_decision/loss.csv", [f"{v:.4f}" for v in x], s[column])
    name = {k: export.run_policy(*v) for k, v in LIVE_METHODS.items()}
    name = {**{k: export.method(p.id) for k, p in name.items()}, "static x recipe": "static_portfolio"}

    def exported(part, columns, file):
        x = pd.concat([part(results[(LIVE["preplanned"], s)], out[(LIVE["preplanned"], s)][0]).assign(split=tag) for s, tag in common.SPLITS.items()])
        x["method"], x["deadline_s"], x["batch"] = x.method.map(name), x.budget_ms / 1000, x.batch.str.split("|").str[-1]
        ours = x[["split", "method", "layout", "deadline_s", "batch", *columns]].to_csv(index=False, float_format="%.8g").splitlines()
        theirs = common.read_csv(paths.NUMBERS / file, dtype=str, keep_default_na=False).agg(",".join, axis=1)
        T.many(f"C numbers/{file} (as sets of lines)", sorted(ours[1:]), sorted(theirs))
    exported(lambda r, W: W.reset_index(), ["loss_live", "loss_sim"], "live_batches.csv")
    exported(lambda r, W: r[0], ["instance", "loss_live", "loss_sim"], "live_jobs.csv.gz")
    exported(lambda r, W: r[1], ["start_ms", "end_ms", "late_ms"], "live_lateness.csv")
    for w in T.n:
        print(f"  {w:58s} {T.good[w]:>7d} / {T.n[w]:<7d}" + (f"  FIRST: {T.first[w]}" if T.good[w] != T.n[w] else ""))
    ok = all(T.good[w] == T.n[w] > 0 for w in T.n)
    print(f"GATE LIVE {'PASS' if ok else 'FAIL'}  ({time.perf_counter() - t0:.0f} s)")
    return not ok


if __name__ == "__main__":
    sys.exit(main())
