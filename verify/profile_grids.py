"""Claim: every stored profile's grid of iteration counts follows the paper's rule (design note 8, part 1), with the trivial bound.

    .venv/bin/python verify/profile_grids.py [--report DIR] [--workers 8] [--only ALGO[,ALGO]] [--limit N]

No device. For every stored SA, bSB, dSB and dSB-on-FPGA profile of the 4,393 instances, the passes of `paper_rule` are replayed
with a sampler that returns the stored row at a stored count and refuses any other count. Compared with the metadata file:
- L - 1 = ceil(n (1 + ln(1 + n density))) from the metadata file's n and density equals its `L_trace` - 1;
- pass 1: the measurement order equals `adaptive.order`;
- pass 2 (29 Nov): runs exactly where the metadata file has its block (`extension` or `extension.previous` with `nmax`), with the
  same top count N_max, measurement order and new counts;
- pass 3 (14 Dec): runs exactly where the metadata file has its block, with the same stop reason and new counts; for the 120 profiles
  measured by one script, also every call (count, phase, kept) in order. Whether a call fits 5 s: the one-script metadata files record
  every call's measured time, the others only the kept ones (a doubling or cut probe not in the stored grid is taken as measured
  over 5 s; every kept one is checked to be within 5 s);
- the replayed grid equals the stored grid.
A 14 Dec extension that kept no count (every probe over 5 s) left no block in the stored metadata file (the merge recorded only kept
counts); such a replay ('limit', nothing new) is counted separately as `extend_unrecorded`, not as a mismatch.
Tabu: every stored tabu profile is selected again from its long run (data/raw/tabu_runs): the top count from the measured tabu
call times the metadata file names (`within_time(5000, F, s)`, the faster machine), the selected checkpoints, and every row bit for bit.

Prints counts per algorithm and pool and every mismatch with its reason; with --report, writes profile_grids.txt and
profile_grids.csv there (the workflow rule: data/results/verify/). Exits 1 on any mismatch.
"""
import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from qubo_portfolio import gap, paths
from qubo_portfolio.data import layout
from qubo_portfolio.measure import paper_rule as R
from qubo_portfolio.measure.profile_builder import build_profile
from qubo_portfolio.measure.samplers import TabuRunsSampler

DATA = paths.DATA
SETS = ("sa", "bsb", "dsb", "dsb_fpga")
REASON = {"5s": "limit", "flat": "flat", "flat_at_end": "flat_at_end", "end_past_budget": "end_past_limit",
          "max_doublings": "max_steps"}
TIMING_DIRS = {"experiments/timing_models/results/measurements/tabu_cpu": "raw/timings/m1/calls_2026-12-15/tabu_cpu",
               "experiments/timing_models/results/measurements/strix_tabu": "raw/timings/m2/calls_2026-12-15/tabu"}
TIMING_KEY = {"mqlib": "mqlib", "generated": "native_set_a_n1000"}


class StoredRows:
    """The stored rows of one profile; a count the profile does not hold is refused."""
    name = "stored"

    def __init__(self, counts, rows):
        self.rows = {int(c): rows[i] for i, c in enumerate(counts)}

    def prepare(self, instance, seed):
        pass

    def sample(self, N, runs):
        if int(N) not in self.rows:
            raise LookupError(f"asked for N = {N}, not a stored count")
        return self.rows[int(N)]

    def settings(self):
        return dict(stored=True)


def stored_blocks(side):
    """(the 29 Nov block or None, the 14 Dec block or None, one_script)."""
    ext = side.get("extension")
    if not ext:
        return None, None, False
    if ext.get("inline"):
        return None, ext, True
    if "previous" in ext:
        return ext["previous"] or None, ext, False
    return ext, None, False


def fits_of(side, dec, one_script):
    """fits(N) from what the metadata file records about the 5 s calls."""
    if one_script:
        ms = {c["N"]: c["ms"] for c in side["adaptive"]["calls"]}
        ms.update({c["N"]: c["ms"] for c in dec["calls"]})

        def fits(N):
            if N not in ms:
                raise LookupError(f"fits({N}): the stored run made no call of {N}")
            return ms[N] <= R.LIMIT_MS
        return fits
    kept = set(dec["grid_new"]) if dec else set()
    return lambda N: N in kept


def replay(job):
    pool, algo, name = job
    f = DATA / layout.path("profile", pool, name, algo)
    side = json.loads(f.with_suffix(".json").read_text())
    rows = np.load(f)
    counts = np.asarray(side["grid"], np.int64)
    nov, dec, one_script = stored_blocks(side)
    out = dict(pool=pool, algorithm=algo, instance=name, one_script=one_script, jump_stored=nov is not None,
               extend_stored=dec is not None, extend_unrecorded=False, points=len(counts), problems=[])
    bad = out["problems"]
    inst = R.Instance(pool, name, int(side["n"]), float(side["density"]))
    if R.trace_steps(inst.n, inst.density) != int(side["L_trace"]) - 1:
        bad.append(f"L - 1 = {R.trace_steps(inst.n, inst.density)} from n and density, metadata file L_trace - 1 = {side['L_trace'] - 1}")
    if dec is not None and not one_script:
        over = [(N, ms) for N, ms in zip(dec["grid_new"], dec["call_ms"]) if ms > R.LIMIT_MS]
        if over:
            bad.append(f"14 Dec: kept calls over 5 s {over}")
    passes = R.paper_passes(algo, inst, fits=fits_of(side, dec, one_script), one_script=one_script)
    try:
        p = build_profile(StoredRows(counts, rows), inst, passes=passes)
    except LookupError as e:
        bad.append(f"replay: {e}")
        return out
    rec = {r["name"]: r for r in p.info["passes"]}
    if rec["base"]["order"] != side["adaptive"]["order"]:
        bad.append("base: measurement order differs")
    if "jump" in rec:
        j = rec["jump"]
        if (j["reason"] is None) != (nov is not None):
            bad.append(f"jump: replayed {'ran' if j['reason'] is None else 'skipped (' + j['reason'] + ')'}, stored "
                       f"{'ran' if nov else 'did not'}")
        elif nov is not None:
            if j["top"] != nov["nmax"]:
                bad.append(f"jump: N_max {j['top']} != stored {nov['nmax']}")
            if j["order"] != nov["order"]:
                bad.append("jump: measurement order differs")
            if j["new"] != nov["grid_new"]:
                bad.append("jump: new counts differ")
    elif nov is not None:
        bad.append("jump: stored, but the instance has no predicted 2 s count")
    e = rec["extend"]
    out["extend_unrecorded"] = dec is None and e["reason"] == "limit" and not e["new"]
    if dec is None:
        if e["reason"] != "flat_at_end" and not out["extend_unrecorded"]:
            bad.append(f"extend: replayed {e['reason']} with {len(e['new'])} new counts, stored not extended")
    else:
        if e["reason"] != REASON[dec["reason"]]:
            bad.append(f"extend: reason {e['reason']} != stored {dec['reason']}")
        if e["new"] != dec["grid_new"]:
            bad.append("extend: new counts differ")
        if one_script:
            got = [(c["N"], c["phase"], c["kept"]) for c in e["calls"]]
            want = [(c["N"], c["phase"], c["kept"]) for c in dec["calls"]]
            if got != want:
                bad.append("extend: calls differ")
    if not np.array_equal(p.counts, counts):
        bad.append("grid differs")
    return out


def tabu_budgets(side_times, cache={}):
    """key -> the moves a 5 s call affords on the faster machine, from the measured call times the metadata file names (tabu_curve.py
    measured_times: a folder's fit.csv, F_direct_ms and s_direct_ms, where it has one; else the medians of its trials)."""
    key = tuple(side_times)
    if key not in cache:
        best = {}
        for folder in side_times:
            parent = next(x for x in TIMING_DIRS if folder.startswith(x + "/"))
            d = DATA / (TIMING_DIRS[parent] + folder[len(parent):])
            if (d / "fit.csv").exists():
                t = pd.read_csv(d / "fit.csv")
                t = t[t.configuration.str.startswith("tabu/")]
                keys, F, s = t.key, t.F_direct_ms, t.s_direct_ms
            else:
                t = pd.read_csv(d / "trials.csv").groupby("key")[["F_s", "s_ms"]].median()
                keys, F, s = t.index, 1e3 * t.F_s, t.s_ms
            for k, F_ms, s_ms in zip(keys, F, s):
                best[k] = max(best.get(k, 0), R.within_time(R.LIMIT_MS, F_ms, s_ms))
        cache[key] = best
    return cache[key]


def reselect_tabu(job):
    pool, _, name = job
    f = DATA / layout.path("profile", pool, name, "tabu")
    side = json.loads(f.with_suffix(".json").read_text())
    out = dict(pool=pool, algorithm="tabu", instance=name, one_script=False, jump_stored=False, extend_stored=False,
               extend_unrecorded=False, points=len(side["grid"]), problems=[])
    bad = out["problems"]
    n_budget = tabu_budgets(side["times"]).get(f"{TIMING_KEY[pool]}:{name}")
    if n_budget != side["n_budget"]:
        bad.append(f"top count {n_budget} from the measured times != stored n_budget {side['n_budget']}")
        n_budget = side["n_budget"]
    inst = R.Instance(pool, name, int(side["n"]), float(side["density"]))
    sampler = TabuRunsSampler(DATA)
    sampler.prepare(inst, 0)
    v = R.value(*gap.bound(pool, name))
    p = build_profile(sampler, inst, passes=[R.tabu_pass(sampler.checkpoints, n_budget, v)])
    if not np.array_equal(p.counts, np.asarray(side["grid"], np.int64)):
        bad.append("grid differs")
    else:
        idx = R.tabu_selection(sampler.checkpoints, sampler.rows, n_budget, v)
        if not np.array_equal(sampler.checkpoints[idx], p.counts):
            bad.append("tabu_selection differs from the builder")
        stored = np.load(f)
        if stored.shape != p.energies.shape or not np.array_equal(stored, p.energies):
            bad.append("rows differ from the long run's")
    return out


def jobs(only, limit):
    names = {pool: sorted(p.stem for p in (DATA / f"raw/profiles/{pool}/sa").glob("*.json")) for pool in layout.POOLS}
    out = []
    for algo in only:
        for pool in layout.POOLS:
            out += [(pool, algo, x) for x in names[pool][:limit]]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default=",".join(SETS + ("tabu",)))
    ap.add_argument("--limit", type=int, default=None, help="first N instances per pool (a quick look; not the claim)")
    a = ap.parse_args()
    only = a.only.split(",")
    todo = jobs(only, a.limit)
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(check_one, todo, chunksize=32))
    d = pd.DataFrame(rows)
    d["ok"] = d.problems.map(len) == 0
    d["problems"] = d.problems.map("; ".join)
    lines = ["Profile grids against the paper's rule (verify/profile_grids.py; trivial bound; no device)", ""]
    for (algo, pool), g in d.groupby(["algorithm", "pool"], sort=False):
        extra = "" if algo == "tabu" else (f"  (jump stored {int(g.jump_stored.sum())}, doublings stored {int(g.extend_stored.sum())}"
                                           f" + unrecorded {int(g.extend_unrecorded.sum())}, one script {int(g.one_script.sum())})")
        lines.append(f"{algo:9s} {pool:10s} {int(g.ok.sum()):5d} / {len(g):5d} equal{extra}")
    lines.append(f"{'all':9s} {'':10s} {int(d.ok.sum()):5d} / {len(d):5d} equal")
    bad = d[~d.ok]
    if len(bad):
        lines += ["", f"{len(bad)} mismatches:"] + [f"  {r.algorithm} {r.pool} {r.instance}: {r.problems}" for r in bad.itertuples()]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if a.report:
        a.report.mkdir(parents=True, exist_ok=True)
        (a.report / "profile_grids.txt").write_text(text)
        d.drop(columns="ok").to_csv(a.report / "profile_grids.csv", index=False)
    sys.exit(1 if len(bad) else 0)


def check_one(job):
    try:
        return reselect_tabu(job) if job[1] == "tabu" else replay(job)
    except Exception as e:   # reported as a mismatch, never hidden
        return dict(pool=job[0], algorithm=job[1], instance=job[2], one_script=False, jump_stored=False, extend_stored=False,
                    extend_unrecorded=False, points=0, problems=[f"error: {type(e).__name__}: {e}"])


if __name__ == "__main__":
    main()
