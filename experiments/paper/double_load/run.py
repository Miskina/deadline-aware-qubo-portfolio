"""Plan and simulate the six methods on every batch of two jobs per device of a split.

    python -m experiments.paper.double_load.run results/paper_quick/double_load/validation --workers 4

As experiments.paper.main.run: --models, --features and --recipes, by default the paper's stored ones."""
import argparse
import shutil
from collections.abc import Iterator, Mapping
from pathlib import Path

import numpy as np

from experiments.paper.double_load import setup
from experiments.paper.main.setup import Known
from qubo_portfolio import paths
from qubo_portfolio.data.feature_times import feature_ms
from qubo_portfolio.data.tables import read_exact
from qubo_portfolio.evaluation import double_load
from qubo_portfolio.evaluation.experiment import inputs, play
from qubo_portfolio.evaluation.experiment.provenance import Reads
from qubo_portfolio.evaluation.export import METHODS, PREDICTORS
from qubo_portfolio.evaluation.results import run as stored_run
from qubo_portfolio.evaluation.results import write
from qubo_portfolio.evaluation.results.tables import Manifest
from qubo_portfolio.fitting import static_portfolio
from qubo_portfolio.scheduling.baselines import Recipe
from qubo_portfolio.scheduling.problem import Prediction


def no_own_end(job: str, configuration: str) -> int:
    raise RuntimeError("none of these methods is given the end of a job's own profile")


def plans(run: inputs.StoredRun, predictions: Mapping[str, Prediction], recipes: Path) -> play.Plans:
    chosen = read_exact(recipes).set_index(["layout", "budget_ms"]).recipe
    decision, features = double_load.decision_ms(read_exact(setup.CHARGE)), dict(zip(run.names, feature_ms(run.names)))
    caps = static_portfolio.caps(predictions["forest"].training, run.profile_set)   # type: ignore[attr-defined]

    def of_batch(c: play.Setting, number: int, jobs: play.Jobs) -> Iterator[play.Attempt]:
        slowest = float(np.max([features[n] for n in jobs]))
        for name, m in setup.ROWS.items():
            batch = run.batch_of(c.layout, jobs, c.deadline_ms, static_portfolio.planning_ms(c.deadline_ms, decision[name, c.layout], slowest))
            planner = m.planner(Known(no_own_end, {}, Recipe.parse(chosen[c.layout, c.deadline_ms]), caps, batch.planning_ms))
            planned = planner.plan(batch, predictions[m.predictor or "forest"])
            yield play.Attempt(METHODS[name].id, batch, planned, {"predicted": planned.value}, m.order)
    return of_batch


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("out", type=Path)
    a.add_argument("--models", type=Path, default=paths.MODELS, help="the folder with timing/ and performance/")
    a.add_argument("--recipes", type=Path, default=paths.DOUBLE_LOAD / "validation/choice.csv", help="the static portfolio of every layout and deadline")
    a.add_argument("--features", type=Path, default=paths.FEATURES, help="the folder of the features the models read")
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--limit", type=int, help="only the first batches of every cell (a trial, not the study)")
    args = a.parse_args()
    out = args.out.resolve()
    reads, split, version = Reads(*setup.CODE), out.name, out.parents[1].name
    run = inputs.StoredRun(split, args.models, args.features)
    batches = {c: b[:args.limit] for c, b in setup.all_batches(split).items()}
    used = {p: own for p, own in PREDICTORS.items() if p in {m.predictor for m in setup.ROWS.values()}}
    curves = inputs.predictions(run, tuple(used.values()), workers=args.workers)
    parts, made_with = out.with_name(split + ".parts"), f"{reads.fingerprint(args.models / "timing", args.models / "performance", args.features)} {args.recipes.read_text()}"
    outcomes = play.play(plans(run, {p: curves[own] for p, own in used.items()}, args.recipes), batches, run, inputs.Truth(run, args.workers), parts, made_with, args.workers)
    b, j, extra = play.tables(outcomes, batches, setup.STUDY, split, version, stored_run.families(), inputs.references(run.pool, args.workers))
    calls, made = play.call_table(outcomes, batches, setup.STUDY, split, version), reads.record(without=parts)
    write.write(out, b, j, Manifest(version, setup.STUDY, "simulated", made["inputs"], {}, [], [METHODS[m].id for m in setup.ROWS], sum(map(len, batches.values())), {},
                                    f"planned and simulated here from the models in {args.models}, the stored profiles and measured times", made=made), extra, calls)
    shutil.rmtree(parts)


if __name__ == "__main__":
    main()
