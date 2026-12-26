"""Score the live runs of a split from the devices' stored energies and clocks, and simulate the plans that were sent. No device is used.

    python -m experiments.paper.live.run results/paper_quick/live/validation

extra (of the live results): the batch's start, end and delay past the deadline in ms, and its launched calls that gave no draws."""
import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from experiments.paper.live import setup
from qubo_portfolio import gap, paths
from qubo_portfolio.evaluation import live
from qubo_portfolio.evaluation.experiment import inputs, play
from qubo_portfolio.evaluation.experiment.provenance import Reads
from qubo_portfolio.evaluation.results import run as stored_run
from qubo_portfolio.evaluation.results import write
from qubo_portfolio.evaluation.results.tables import RESULT, Manifest


def scored(protocol: str, split: str, run: inputs.StoredRun, truth: inputs.Truth) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(job rows, extra rows) of one day's runs."""
    def batch_of(layout, jobs, deadline_ms, planning_ms):
        return run.batch_of(layout, jobs, deadline_ms, planning_ms)
    jobs, extra, zero = [], [], dict(zip(run.names, run.v0))
    for plan in sorted((paths.RAW / "live" / stored_run.LIVE[protocol] / split).glob("*/plan.json")):
        method, sent = live.read_plan(plan.parent, batch_of)
        bounds = {n: gap.bound(run.pool[n], n) for b in sent for n in b.batch.jobs}
        calls = [{k: v for k, v in c.items() if k in ("batch", "job", "N", "read", "lowest")} for c in live.read_calls(plan.parent, sent, bounds)]
        values, ends = live.live_values(calls, sent, zero), live.ends(plan.parent, sent).set_index("batch")
        for b in sent:
            key = dict(study=setup.STUDY, protocol=protocol, split=split, workload=1, layout=b.layout, deadline_ms=int(b.batch.deadline_ms), batch=int(b.key.split("|")[-1]),
                       policy=setup.POLICY[method])
            simulated = live.simulated_values(b, run.measured(b.batch), truth.reader(b.batch, "gap_first"))
            for name, value in zip(setup.RUNS[protocol], ({n: values[b.key, n] for n in b.batch.jobs}, simulated)):
                jobs += [{**key, "run": name, "position": p, "instance": n, "value": value[n], "planned_calls": len(b.plan[n])} for p, n in enumerate(b.batch.jobs)]
            e = ends.loc[b.key]
            extra.append({**key, "run": setup.RUNS[protocol][0], "start_ms": e.start_ms, "end_ms": e.end_ms, "late_ms": e.late_ms,
                          "unread": sum(c["batch"] == b.key and c["N"] >= 0 and not c["read"] for c in calls)})
    return jobs, extra


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("out", type=Path)
    a.add_argument("--workers", type=int, default=4)
    args = a.parse_args()
    out = args.out.resolve()
    reads, split, version = Reads(setup.HERE), out.name, out.parents[1].name
    run = inputs.StoredRun(split)   # with the stored call-time models: a call's length at launch was set by the predictions of the plans that were sent
    truth, jobs, extra = inputs.Truth(run, args.workers), [], []
    for protocol in setup.SENT:
        j, e = scored(protocol, split, run, truth)
        jobs += j
        extra += e
    x = pd.DataFrame(jobs)
    nothing = x[RESULT].drop_duplicates().assign(planning_ms=float("nan"))
    b, j = play.scored(x, nothing, stored_run.families(), inputs.references(run.pool, args.workers), "the devices' stored energies; simulated here")
    made = reads.record()
    write.write(out, b, j, Manifest(version, setup.STUDY, "live", made["inputs"], {}, [], sorted(set(b.policy)), len(b[["protocol", "layout", "deadline_ms", "batch"]].drop_duplicates()), {},
                                    "the plans sent to the devices in December, scored and simulated here", made=made), pd.DataFrame(extra)[[*RESULT, "start_ms", "end_ms", "late_ms", "unread"]])


if __name__ == "__main__":
    main()
