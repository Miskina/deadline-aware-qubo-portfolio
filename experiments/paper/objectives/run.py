"""Plan and simulate every row on every batch.

    python -m experiments.paper.objectives.run results/paper_quick/objectives/validation --workers 4
    python -m experiments.paper.objectives.run results/paper_full/objectives/validation --models results/paper_full/models

The folder is results/<version>/<experiment>/<split>. Without --models and --features it plans with the paper's stored ones."""
import argparse
import shutil
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.paper.objectives import setup
from qubo_portfolio import paths
from qubo_portfolio.data.feature_times import feature_ms
from qubo_portfolio.evaluation import double_load
from qubo_portfolio.evaluation.experiment import inputs, play
from qubo_portfolio.evaluation.experiment.provenance import Reads
from qubo_portfolio.evaluation.results import run as stored_run
from qubo_portfolio.evaluation.results import write
from qubo_portfolio.evaluation.results.tables import Manifest
from qubo_portfolio.scheduling.local_search import job_state
from qubo_portfolio.scheduling.objectives import StateRule, measures
from qubo_portfolio.scheduling.problem import Batch, Prediction
from qubo_portfolio.scheduling.waterfill import WaterFilling, all_pairs, lower_each_device

FOREST, LOCAL_SEARCH = "et_q_plain", "cp_Et"   # the run's names


class Times:
    """The devices' time of each batch: the deadline less the chosen policy's measured decision time. A row that is not charged for its
    search gets the search's measured time back."""

    def __init__(self, run: inputs.StoredRun) -> None:
        charge, own = pd.read_csv(setup.CHARGE), pd.read_csv(paths.RUN / "overhead_plan.csv")   # pandas' fast parser, as the paper's run
        self.run, self.decision, self.features = run, double_load.decision_ms(charge), dict(zip(run.names, feature_ms(run.names)))
        at_two = charge.set_index(["layout", "factor", "what"]).solve_ms
        at_one = own.set_index(["layout", "model", "policy"]).solve_ms
        self.search = {(w, x): float(at_one[x, FOREST, LOCAL_SEARCH] if w == 1 else at_two[x, w, f"{FOREST}|{LOCAL_SEARCH}"])
                       for w in setup.WORKLOADS for x in setup.LAYOUTS}

    def planning_ms(self, c: play.Setting, number: int, jobs: play.Jobs) -> float:
        if c.workload == 1:
            return self.run.planning_ms(c.deadline_ms, FOREST, LOCAL_SEARCH, c.layout, number)
        return c.deadline_ms - (self.decision[double_load.LOCAL_SEARCH, c.layout] + float(np.max([self.features[n] for n in jobs])))


def once(rule: StateRule, built: dict) -> StateRule:
    """The rule, building a job's state once per time of the devices: the rows share them."""
    def state(batch, j, profiles, reference=all_pairs):
        key = rule, batch.planning_ms, j
        if key not in built:
            built[key] = rule(batch, j, profiles, reference)
        return built[key]
    return state


def plans(run: inputs.StoredRun, prediction: Prediction, times: Times) -> play.Plans:
    def of_batch(c: play.Setting, number: int, jobs: play.Jobs) -> Iterator[play.Attempt]:
        known: Batch = run.batch_of(c.layout, jobs, c.deadline_ms, times.planning_ms(c, number, jobs))
        start, built, chosen = WaterFilling(all_pairs, (lower_each_device,)).plan(known, prediction).plan, {}, None
        for name, row in setup.ROWS.items():
            batch = known if row.charged else replace(known, planning_ms=known.planning_ms + times.search[c.workload, c.layout])
            planner = setup.planner(row, start)
            planner.state = once(planner.state, built)
            planned = planner.plan(batch, prediction)
            taken = [planned.counts["order"][j] for j in jobs]   # type: ignore[index]
            chosen = taken if name == setup.CHOSEN else chosen
            largest, mean = measures([once(job_state, built)(batch, q, prediction.possible_profiles(j), all_pairs) for q, j in enumerate(jobs)], taken)
            n = planned.counts
            yield play.Attempt(name, batch, planned, dict(score=planned.value, emax=largest, max_mean=mean, moves=n["moves"], transfers=n["transfers"],
                                                          tie_moves=n["settled"], same_as_1=taken == chosen))
    return of_batch


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("out", type=Path)
    a.add_argument("--models", type=Path, default=paths.MODELS, help="the folder with timing/ and performance/")
    a.add_argument("--features", type=Path, default=paths.FEATURES, help="the folder of the features the models read")
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--limit", type=int, help="only the first batches of every cell (a trial, not the study)")
    args = a.parse_args()
    reads, version = Reads(setup.HERE), args.out.resolve().parents[1].name
    run = inputs.StoredRun(setup.SPLIT, args.models, args.features)
    prediction = inputs.predictions(run, (FOREST,), workers=args.workers)[FOREST]
    batches = {play.Setting(*c): b[:args.limit] for c, b in setup.all_batches().items()}
    parts = args.out.with_name(args.out.name + ".parts")
    outcomes = play.play(plans(run, prediction, Times(run)), batches, run, inputs.Truth(run, args.workers), parts, f"{reads.fingerprint(args.models / "timing", args.models / "performance", args.features)} {args.limit}", args.workers)
    b, j, extra = play.tables(outcomes, batches, setup.STUDY, setup.SPLIT, version, stored_run.families(), inputs.references(run.pool, args.workers))
    made = reads.record(without=parts)
    write.write(args.out, b, j, Manifest(version, setup.STUDY, "simulated", made["inputs"], {}, [], list(setup.ROWS), sum(map(len, batches.values())), {},
                                         f"planned and simulated here from the models in {args.models}, the stored profiles and measured times", made=made), extra)
    shutil.rmtree(parts)


if __name__ == "__main__":
    main()
