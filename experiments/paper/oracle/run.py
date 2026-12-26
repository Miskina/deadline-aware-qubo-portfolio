"""Find the best possible plan of every test batch and simulate it.

    python -m experiments.paper.oracle.run results/paper_quick/oracle/test --workers 4

extra: the solver's loss, its lower bound, the integer programs decided, and whether its time limit (60 s a batch) ended the search. The models
play no part; the results are the same in every version."""
import argparse
import shutil
from collections.abc import Iterator
from pathlib import Path

from experiments.paper.oracle import setup
from qubo_portfolio.evaluation import oracle
from qubo_portfolio.evaluation.experiment import inputs, play
from qubo_portfolio.evaluation.experiment.provenance import Reads
from qubo_portfolio.evaluation.results import run as stored_run
from qubo_portfolio.evaluation.results import write
from qubo_portfolio.evaluation.results.tables import Manifest


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("out", type=Path)
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--limit", type=int, help="only the first batches of every cell (a trial)")
    args = a.parse_args()
    out = args.out.resolve()
    reads, version = Reads(setup.HERE), out.parents[1].name
    run = inputs.StoredRun(setup.SPLIT)
    truth, references = inputs.Truth(run, args.workers), inputs.references(run.pool, args.workers)
    batches = {c: b[:args.limit] for c, b in setup.all_batches().items()}

    def plans(c: play.Setting, number: int, jobs: play.Jobs) -> Iterator[play.Attempt]:
        best = oracle.solve(setup.known(run, truth, references, c, jobs), c.deadline_ms, len(run.layouts[c.layout]))
        calls = [[(x.pair.device, x.pair.configuration, x.N, x.copies) for x in best.plan if x.job == j] for j in range(len(jobs))]
        extra = {"solver_loss": best.loss, "bound": best.bound, "programs": best.programs, "stopped": int(best.stopped)}
        yield play.Attempt(setup.POLICY, setup.measured_batch(run, c, jobs), setup.as_planned(jobs, calls, best.loss), extra)
    parts = out.with_name(out.name + ".parts")
    outcomes = play.play(plans, batches, run, truth, parts, f"{reads.fingerprint()} {oracle.LIMIT_S}", args.workers)
    b, j, extra = play.tables(outcomes, batches, setup.STUDY, setup.SPLIT, version, stored_run.families(), references)
    calls, made = play.call_table(outcomes, batches, setup.STUDY, setup.SPLIT, version), reads.record(without=parts)
    write.write(out, b, j, Manifest(version, setup.STUDY, "simulated", made["inputs"], {}, [], [setup.POLICY], len(b), {}, "solved and simulated here on the measured data", made=made), extra, calls)
    shutil.rmtree(parts)


if __name__ == "__main__":
    main()
