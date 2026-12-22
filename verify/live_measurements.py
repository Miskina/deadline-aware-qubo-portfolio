"""Audit the 17 December on-clock experiment from saved measurements, without running solvers.

    python verify/live_measurements.py [--data DATA]

Needs NumPy, pandas, datasets/live.json and the measurements, processed and results
parts of the release. Uses the exported (rounded) best and random references. The
simulation column is the archived comparator. gate_live.py separately replays it.
"""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DAY = "2026-12-17"
LAYOUTS = {"cpu_gpu": 2, "cpu_gpu_strix": 3, "cpu_gpu_strix_fpga": 4}
BUDGETS = (500, 1000, 2000, 3000, 5000)
EPS = 1e-9  # milliseconds, historical deadline tolerance
DRAWS, RANK = 1024, 11


def check(ok, where):
    if not ok:
        raise ValueError(where)


def table(file):
    with file.open(newline="") as stream:
        return list(csv.DictReader(stream))


def indexed(rows, fields):
    out = {}
    for row in rows:
        key = tuple(row[k] for k in fields)
        check(key not in out, ("duplicate", key))
        out[key] = row
    return out


def launch(call, left):
    if call["t_ms"] <= left + EPS:
        return call["N"]
    if call["Fm"] > left + EPS:
        return -1
    step = call["g"]
    return min(call["N"], int(max(0., left - call["Fm"]) / call["sm"]) // step * step)


def inspect_batch(folder, plan, batch, stats):
    """Check the device clocks and reconstruct both readings directly from per-call energies."""
    key, budget = batch["key"], batch["budget_ms"]
    root = folder / "batches" / key.replace("|", "_")
    made = json.loads((root / "made.json").read_text())
    done = json.loads((root / "done.json").read_text())
    check(done["mode"] == "inline" and done["stop_at_B"] and made["batch"] == batch, key)
    decision = made["decision"]
    start = decision["D_ms"]
    parts = sum(decision[f + "_ms"] for f in ("inputs", "timing", "plan", "lists"))
    check(0 <= parts <= start == batch["start_ms"] and start <= decision["sent_ms"], key)
    check(batch["planned_start_ms"] == decision["D_hat_ms"], key)
    devices = indexed(table(root / "devices.csv"), ["slot"])
    calls = indexed(table(root / "calls.csv"), ["slot", "position"])
    check(len(devices) == len(batch["devices"]) == len(batch["jobs"]), key)
    check(len(calls) == sum(len(d["calls"]) for d in batch["devices"]), key)
    readings = [defaultdict(list), defaultdict(list)]
    seen, offsets, starts, ends = set(), Counter(), [], []
    seeds = set()
    with np.load(root / "energies.npz", allow_pickle=False) as archive:
        for device in sorted(batch["devices"], key=lambda d: d["slot"]):
            slot = str(device["slot"])
            dev = devices[slot,]
            check(dev["batch"] == key and float(dev["start_ms"]) == start and not int(dev["aborted"]), key)
            clock, count = start, 0
            for pos, call in enumerate(device["calls"]):
                stats["planned"] += 1
                r = calls[slot, str(pos)]
                name = call["job"]
                k = offsets[name]
                offsets[name] += 1
                where = (key, slot, pos, name)
                check(r["batch"] == key and r["job"] == name and name in batch["jobs"] and int(r["k"]) == k, where)
                check(r["configuration"] == call["configuration"] and int(r["N_planned"]) == call["N"], where)
                seed_key = f"{plan['plan_id']}|{key}|{name}|{k}".encode()
                seed = int.from_bytes(hashlib.sha256(seed_key).digest()[:4], "big") & 0x7FFFFFFF
                check(int(r["seed"]) == seed and seed not in seeds and not int(r["aborted"]), where)
                seeds.add(seed)
                t, end, wall = (float(r[f]) for f in ("start_clock_ms", "end_clock_ms", "wall_ms"))
                n = int(r["N"])
                check(np.isfinite(end) and clock <= t <= end and 0 <= wall <= end - t + EPS, where)
                check(n == launch(call, budget - t), where)
                clock = end
                if n < 0:
                    check(t == end and wall == 0, where)
                    continue
                count += 1
                starts.append(t)
                stats["launched"] += 1
                late = end > budget + EPS
                check(bool(int(r["late"])) == late, where)
                stats["late calls"] += int(late)
                entry = f"{name}|{k}"
                seen.add(entry)
                raw = archive[entry]
                finite = raw[np.isfinite(raw)]
                skipped = int(float(r.get("part_runs_skipped") or 0))
                check(raw.shape == (DRAWS,) and not np.isinf(raw).any() and len(finite) + skipped == DRAWS, where)
                steps = float(r["part_steps_done"])
                check(0 <= steps <= n and float(r["N_done"]) == int(steps), where)
                stopped = float(r["part_stopped"]) == 1
                credited = int(steps) if stopped else n
                if not (late and credited == 0):
                    stats["read"] += 1
                    readings[0][name].extend(finite)
                # Change only the test for zero progress. Preserve the late setup-only exclusion.
                if not (late and (steps if stopped else n) == 0):
                    readings[1][name].extend(finite)
                    if late and credited == 0:
                        print("Positive progress discarded", where, r["configuration"], "steps", steps,
                              "finite", len(finite), "skipped", skipped, "end_ms", end)
                        stats["fractional exclusion"] += 1
            check(int(dev["calls"]) == count and float(dev["end_ms"]) == clock, (key, slot))
            ends.append(clock)
        check(len(archive.files) == len(seen) and set(archive.files) == seen, key)
    check(min(starts) == decision["first_call_ms"], key)
    return readings, max(ends), decision


def audit(data):
    batches = json.loads((REPO / "datasets/live.json").read_text())["batches"]
    jobs = {(x["split"], x["size"], x["batch"]): x["instances"] for x in batches}
    check(len(jobs) == len(batches) == 130, "live batch description")
    bounds = indexed([r for pool in ("mqlib", "generated")
                      for r in table(data / f"processed/bounds/{pool}.csv")], ["instance"])
    refs = indexed(table(data / "results/numbers/instances.csv"), ["instance"])
    records, stats = [], Counter()
    for split in ("validation", "test"):
        saved = data / "results/live_readings" / DAY / split
        batch_scores = indexed(table(saved / "batches.csv"), ["batch"])
        job_scores = pd.read_csv(saved / "jobs.csv.gz", float_precision="round_trip").set_index(
            ["batch", "instance"], verify_integrity=True)
        check(len(batch_scores) == 325 and len(job_scores) == 900, split)
        for layout, size in LAYOUTS.items():
            folder = data / "raw/live" / DAY / split / f"et_q_plain__cp_Et__{layout}"
            plan = json.loads((folder / "plan.json").read_text())
            check(plan["rule"] == "resize_setup" and plan["decision"] == "inline", folder)
            source_split = "valid" if split == "validation" else "test"
            check(plan["layout"] == layout and plan["source"]["split"] == source_split, folder)
            index = indexed(plan["batches"], ["key"])
            check(len(index) == len(BUDGETS) * (60 // size), folder)
            for budget in BUDGETS:
                for i in range(60 // size):
                    key = f"{layout}|{budget}|{i}"
                    b = index[key,]
                    check(b["jobs"] == jobs[split, size, i] and b["budget_ms"] == budget, key)
                    readings, end, decision = inspect_batch(folder, plan, b, stats)
                    losses = [[], []]
                    for name in b["jobs"]:
                        lo, scale = (float(bounds[name,][f]) for f in ("L_Q", "C_Q"))
                        best, random = (float(refs[name,][f]) for f in ("gap_best", "gap_random"))
                        for arm, values in enumerate(readings):
                            energy = sorted(values[name])[RANK - 1] if len(values[name]) >= RANK else 0.
                            gap = (energy - lo) / scale
                            if gap < 0 and energy >= lo - 1e-6 * abs(lo):
                                gap = 0.
                            if arm == 0:
                                check(abs(gap - job_scores.at[(key, name), "live"]) < 1e-12, (key, name))
                            losses[arm].append(100 * (gap - best) / (random - best))
                    old, alternative = map(max, losses)
                    row = batch_scores[key,]
                    check(row["layout"] == layout and float(row["budget_ms"]) == budget, key)
                    check(np.isfinite(float(row["loss_sim"])), (key, "simulation"))
                    check(abs(old - float(row["loss_live"])) < 1e-4, (key, old, row["loss_live"]))
                    if old != alternative:
                        print("Changed batch", split, key, "loss (%)", old, "->", alternative)
                    records.append(dict(split=split, layout=layout, ms=budget, archived=old, alternative=alternative,
                                        sim=float(row["loss_sim"]), late_pct=100 * int(end > budget + EPS),
                                        delay_ms=max(end - budget, 0.), overhead=decision["D_ms"] - decision["D_hat_ms"],
                                        dispatch=decision["first_call_ms"] - decision["D_ms"]))
    x = pd.DataFrame(records)
    print(len(x), "batches", dict(stats))
    print("Planning overruns", int((x.overhead > 0).sum()), "median time to first call after planning (ms)", x.dispatch.median())
    cells = x.groupby(["split", "ms", "layout"])[["archived", "alternative", "sim", "late_pct"]].mean()
    summary = cells.groupby(["split", "ms"]).mean()
    summary["max_delay_ms"] = x.groupby(["split", "ms"]).delay_ms.max()
    print(summary.round(6).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("QUBO_PORTFOLIO_DATA", REPO / "data")))
    audit(parser.parse_args().data)
