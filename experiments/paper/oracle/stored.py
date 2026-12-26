"""The paper's stored best plans in the common tables; nothing is solved. Stored are the plans and the batches' losses; the jobs' values are the
stored plans simulated here, refused if a batch's loss is not the stored one.

    python -m experiments.paper.oracle.stored results/stored/oracle/test"""
import argparse
import json
import shutil
from collections.abc import Iterator
from pathlib import Path

from experiments.paper.oracle import setup
from qubo_portfolio import paths
from qubo_portfolio.data.tables import read_exact
from qubo_portfolio.evaluation.experiment import inputs, play
from qubo_portfolio.evaluation.experiment.provenance import Reads
from qubo_portfolio.evaluation.results import run as stored_run
from qubo_portfolio.evaluation.results import write
from qubo_portfolio.evaluation.results.tables import RESULT, Manifest, TableError
from qubo_portfolio.evaluation.results.validation import check_observations

CELL = ["layout", "budget_ms", "batch"]


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("out", type=Path)
    a.add_argument("--workers", type=int, default=4)
    args = a.parse_args()
    out = args.out.resolve()
    reads, folder = Reads(setup.HERE), paths.ORACLE / setup.SPLIT
    run = inputs.StoredRun(setup.SPLIT)
    rows = {(r.layout, int(r.budget_ms), int(r.batch)): r for r in read_exact(folder / "batches.csv").itertuples()}   # type: ignore[arg-type]
    calls = read_exact(folder / "calls.csv.gz").set_index([*CELL, "instance"]).calls.map(json.loads).to_dict()

    def plans(c: play.Setting, number: int, jobs: play.Jobs) -> Iterator[play.Attempt]:
        r = rows[c.layout, c.deadline_ms, number]
        mine = [[(d, configuration, N, copies) for d, configuration, N, _, copies in calls[c.layout, c.deadline_ms, number, n]] for n in jobs]
        extra = {"solver_loss": float(r.loss), "bound": float(r.bound), "programs": int(r.programs), "stopped": int(r.stopped)}   # type: ignore[arg-type]
        yield play.Attempt(setup.POLICY, setup.measured_batch(run, c, jobs), setup.as_planned(jobs, mine, float(r.loss)), extra)   # type: ignore[arg-type]
    batches, parts = setup.all_batches(), out.with_name(out.name + ".parts")
    outcomes = play.play(plans, batches, run, inputs.Truth(run, args.workers), parts, reads.fingerprint(), args.workers)
    b, j, extra = play.tables(outcomes, batches, setup.STUDY, setup.SPLIT, "stored", stored_run.families(), inputs.references(run.pool, args.workers))
    check_observations(b, batches, [setup.POLICY], "the stored plans")
    both = b.merge(extra, on=RESULT, validate="one_to_one")
    if len(rows) != len(b) or bool((both.loss != both.solver_loss).any()):
        raise TableError("the stored plans do not give the stored losses")
    planned, made = play.call_table(outcomes, batches, setup.STUDY, setup.SPLIT, "stored"), reads.record(without=parts)
    write.write(out, b, j, Manifest("stored", setup.STUDY, "simulated", made["inputs"], {}, ["value", "loss", "family", "pool"], [setup.POLICY], len(b), {},
                                    "the stored plans, simulated here", made=made), extra, planned)
    shutil.rmtree(parts)


if __name__ == "__main__":
    main()
