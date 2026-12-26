"""Plan and simulate the 29 methods on every batch of a split.

    python -m experiments.paper.main.run results/paper_quick/main/validation --workers 4
    python -m experiments.paper.main.run results/paper_full/main/test --models results/paper_full/models --features results/paper_full/features \
        --recipes results/paper_full/models/static_portfolio.csv

The folder is results/<version>/<experiment>/<split>. Without --models and --features it plans with the paper's stored ones, without --recipes with
the static portfolio the paper chose on the training batches."""
import argparse
import shutil
from collections.abc import Iterator
from pathlib import Path

from experiments.paper.main import setup
from qubo_portfolio import paths
from qubo_portfolio.data.tables import read_exact
from qubo_portfolio.evaluation.experiment import inputs, play
from qubo_portfolio.evaluation.experiment.provenance import Reads
from qubo_portfolio.evaluation.export import METHODS, PREDICTORS
from qubo_portfolio.evaluation.results import run as stored_run
from qubo_portfolio.evaluation.results import write
from qubo_portfolio.evaluation.results.tables import Manifest
from qubo_portfolio.evaluation.results.validation import Batches
from qubo_portfolio.fitting import static_portfolio
from qubo_portfolio.prediction import timing
from qubo_portfolio.prediction.performance.training_mean import local_search_charge
from qubo_portfolio.scheduling.baselines import Recipe
from qubo_portfolio.scheduling.problem import Prediction


class Times:
    """The devices' time of each batch: the deadline less the method's measured decision time and the batch's slowest feature extraction."""

    def __init__(self, run: inputs.StoredRun) -> None:
        self.run, self.timing_call, self.mean_search = run, static_portfolio.timing_call_ms(), local_search_charge(paths.RUN)

    def planning_ms(self, decision: tuple[str, str], c: play.Setting, number: int) -> float:
        features = self.run.decision.features[self.run.tag, len(self.run.layouts[c.layout]), number]
        if decision == setup.TIMING_CALL:
            return static_portfolio.planning_ms(c.deadline_ms, self.timing_call[c.layout], features)
        if decision == setup.MEAN_SEARCH:
            return c.deadline_ms - self.mean_search[c.layout] - features
        return self.run.planning_ms(c.deadline_ms, *decision, c.layout, number)


def predicted(run: inputs.StoredRun, times: Times, batches: Batches, workers: int) -> dict[tuple[str, bool], Prediction]:
    """{(predictor, as single values): prediction}. The training mean is another one as single values (inputs.predictions)."""
    curves = inputs.predictions(run, tuple(PREDICTORS.values()), workers=workers)
    mean, forest = PREDICTORS["training_mean"], curves[PREDICTORS["forest"]]
    singles = {**curves, **inputs.predictions(run, (mean,), uniform_weights=True, training=forest.training)}
    needed = {own: {m.decision for m in setup.ROWS.values() if m.single_values and m.predictor == p and m.order == setup.ENERGY_FIRST} for p, own in PREDICTORS.items()}
    points = inputs.single_values(singles, {own: (run.batch_of(c.layout, jobs, c.deadline_ms, times.planning_ms(d, c, b))
                                                  for d in sorted(decisions) for c, members in batches.items() for b, jobs in enumerate(members))
                                            for own, decisions in needed.items()})
    return {(p, single): (points if single else curves)[own] for p, own in PREDICTORS.items() for single in (False, True)}


def plans(run: inputs.StoredRun, truth: inputs.Truth, predictions: dict[tuple[str, bool], Prediction], times: Times, recipes: Path) -> play.Plans:
    chosen = read_exact(recipes).set_index(["layout", "budget_ms"]).recipe
    couplings = dict(zip(run.names, timing.run_sizes(run.names, [run.pool[n] for n in run.names]).m.astype(int)))
    caps = static_portfolio.caps(predictions["forest", False].training, run.profile_set)   # type: ignore[attr-defined]

    def own_end(job: str, configuration: str) -> int:
        return truth.energy[job][run.profile_set[configuration]].end

    def of_batch(c: play.Setting, number: int, jobs: play.Jobs) -> Iterator[play.Attempt]:
        recipe = Recipe.parse(chosen[c.layout, c.deadline_ms])
        for name, m in setup.ROWS.items():
            batch = run.batch_of(c.layout, jobs, c.deadline_ms, times.planning_ms(m.decision, c, number))
            greedy_ms = times.planning_ms((PREDICTORS[m.predictor], "greedy"), c, number) if m.predictor else batch.planning_ms
            planner = m.planner(setup.Known(own_end, couplings, recipe, caps, greedy_ms))
            planned = planner.plan(batch, predictions[m.predictor or "forest", m.single_values])
            moves, transfers = (planned.counts.get(x) for x in ("moves", "transfers"))
            extra = {"predicted": planned.value, "moves": moves, "transfers": transfers, "steps": None if moves is None else moves + transfers}   # type: ignore[operator]
            yield play.Attempt(METHODS[name].id, batch, planned, extra, m.order)
    return of_batch


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("out", type=Path)
    a.add_argument("--models", type=Path, default=paths.MODELS, help="the folder with timing/ and performance/")
    a.add_argument("--recipes", type=Path, default=paths.BASELINES / "validation/choice.csv", help="the static portfolio of every layout and deadline")
    a.add_argument("--features", type=Path, default=paths.FEATURES, help="the folder of the features the models read")
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--limit", type=int, help="only the first batches of every cell (a trial, not the comparison)")
    args = a.parse_args()
    out = args.out.resolve()
    reads, split, version = Reads(setup.HERE), out.name, out.parents[1].name
    run = inputs.StoredRun(split, args.models, args.features)
    batches = {c: b[:args.limit] for c, b in setup.all_batches(split).items()}
    times, truth = Times(run), inputs.Truth(run, args.workers)
    predictions = predicted(run, times, batches, args.workers)
    parts = out.with_name(split + ".parts")
    made_with = f"{reads.fingerprint(args.models / "timing", args.models / "performance", args.features)} {args.recipes.read_text()}"
    outcomes = play.play(plans(run, truth, predictions, times, args.recipes), batches, run, truth, parts, made_with, args.workers)
    b, j, extra = play.tables(outcomes, batches, setup.STUDY, split, version, stored_run.families(), inputs.references(run.pool, args.workers))
    calls, made = play.call_table(outcomes, batches, setup.STUDY, split, version), reads.record(without=parts)
    write.write(out, b, j, Manifest(version, setup.STUDY, "simulated", made["inputs"], {}, [], [p.id for p in METHODS.values()], sum(map(len, batches.values())), {},
                                    f"planned and simulated here from the models in {args.models}, the stored profiles and measured times", made=made), extra, calls)
    shutil.rmtree(parts)


if __name__ == "__main__":
    main()
