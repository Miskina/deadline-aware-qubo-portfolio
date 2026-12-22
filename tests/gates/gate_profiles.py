"""Device gate of the profile builder (design note 8, "Verification"): rebuild stored profiles at seed 0 with the real samplers
and the paper's passes, and compare with the stored ones: the grid, the measurement order of every pass, and every row both hold,
bit for bit (row 0 included).

    .venv/bin/python tests/gates/gate_profiles.py [--instances a,b,...] [--algorithms sa,bsb,dsb]

Default: four small validation instances of the live set (n <= 300; two Max-Cut, two generated; sparse and dense SB couplings),
chosen so that every pass runs on the device: the 29 Nov jump (g000391 SA and dSB, g000183 SA and dSB, nqa_00287 dSB) and the
14 Dec doublings (g000183: SA cut at 5 s, dSB). SA on this machine's CPU (8 threads), bSB and dSB on its CUDA GPU.
Whether a call fits 5 s is read from the stored record of the 14 Dec calls, as in verify/profile_grids.py (no live timing).
Known exception: an SB row 0 (the all-ones assignment, one float32 GPU evaluation of an energy near -offset) can differ from the
stored one by a float32 rounding step where the stored value came from another GPU (e.g. g001772, n 48: 8 here, 4 stored, at
an offset of 4.9e7); docs/DATA.md "Summation order matters for the SB start row".
Needs the GPU and an idle machine (about 2 min). Exits 1 on any difference.
"""
import argparse
import json
import sys
import time

import numpy as np

from qubo_portfolio import paths
from qubo_portfolio.data import instances, layout
from qubo_portfolio.measure import paper_rule as R
from qubo_portfolio.measure.profile_builder import build_profile
from qubo_portfolio.measure.samplers import SASampler, SBSampler

DATA = paths.DATA
DEFAULT = "g000391,g000183,nqa_00287,nqa_00702"


def record(pool, name):
    """The instance as the rule needs it, from its coefficients: n and the density of its couplings."""
    q, i, j, w = instances.coefficients(pool, name)
    n = len(q)
    return R.Instance(pool, name, n, 2 * len(w) / (n * (n - 1)))


def stored_fits(side):
    """fits(N) from the metadata file's record of the 5 s calls (see verify/profile_grids.py fits_of)."""
    ext = side.get("extension") or {}
    if ext.get("inline"):
        ms = {c["N"]: c["ms"] for c in side["adaptive"]["calls"] + ext["calls"]}
        return lambda N: ms[N] <= R.LIMIT_MS, True
    kept = set(ext.get("grid_new", [])) if "previous" in ext else set()
    return (lambda N: N in kept), False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances", default=DEFAULT)
    ap.add_argument("--algorithms", default="sa,bsb,dsb")
    a = ap.parse_args()
    pools = {r["name"]: r["pool"] for r in json.loads((paths.DATASETS / "instances.json").read_text())["instances"]}
    failures, t_all = 0, time.perf_counter()
    for name in a.instances.split(","):
        pool = pools[name]
        inst = record(pool, name)
        for algo in a.algorithms.split(","):
            f = DATA / layout.path("profile", pool, name, algo)
            side = json.loads(f.with_suffix(".json").read_text())
            stored = np.load(f)
            problems = []
            if R.trace_steps(inst.n, inst.density) != side["L_trace"] - 1:
                problems.append(f"L - 1 from the instance {R.trace_steps(inst.n, inst.density)} != stored {side['L_trace'] - 1}")
            fits, one_script = stored_fits(side)
            sampler = SASampler(threads=8) if algo == "sa" else SBSampler(algo)
            t0 = time.perf_counter()
            p = build_profile(sampler, inst, passes=R.paper_passes(algo, inst, fits=fits, one_script=one_script), seed=0)
            seconds = time.perf_counter() - t0
            grid = np.asarray(side["grid"], np.int64)
            if not np.array_equal(p.counts, grid):
                problems.append(f"grid: new {len(p.counts)} counts to {p.counts[-1]}, stored {len(grid)} to {grid[-1]}")
            rec = {r["name"]: r for r in p.info["passes"]}
            if rec["base"]["order"] != side["adaptive"]["order"]:
                problems.append("base order differs")
            if isinstance(sampler, SASampler) and abs(sampler.T_start - side.get("T_start", sampler.T_start)) > 0:
                problems.append(f"T_start {sampler.T_start!r} != stored {side['T_start']!r}")
            shared = sorted(set(p.counts.tolist()) & set(grid.tolist()))
            pos_new = {c: i for i, c in enumerate(p.counts.tolist())}
            pos_old = {c: i for i, c in enumerate(grid.tolist())}
            differ = [c for c in shared if not np.array_equal(p.energies[pos_new[c]], stored[pos_old[c]])]
            if differ:
                problems.append(f"{len(differ)} of {len(shared)} shared rows differ, first at N = {differ[:5]}")
            failures += bool(problems)
            ran = ", ".join(f"{r['name']} {'ran' if r['reason'] in (None, 'flat', 'limit') else r['reason']}" for r in p.info["passes"])
            print(f"{algo:4s} {name:10s} n {inst.n:4d}: {len(p.counts)} counts to {p.counts[-1]} ({ran}); "
                  f"{len(shared) - len(differ)} / {len(shared)} shared rows bit-identical; {seconds:.1f} s"
                  + ("" if not problems else "\n     FAIL: " + "; ".join(problems)), flush=True)
    print(f"{'PASS' if not failures else f'FAIL ({failures} profiles)'}; device time {time.perf_counter() - t_all:.0f} s")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
