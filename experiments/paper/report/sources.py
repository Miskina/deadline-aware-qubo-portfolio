"""What the report's four scripts read besides the results of the experiments: the version's models, the measured call and decision times,
the live runs' energies, the device checks and the instances. All of it is measurement or input; the few results of the paper it uses are
named FROM_THE_PAPER below and marked as such in the report."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from qubo_portfolio import gap, paths
from qubo_portfolio.data import batches, datasets, portfolio
from qubo_portfolio.data.tables import read_exact
from qubo_portfolio.evaluation import double_load, live
from qubo_portfolio.evaluation.experiment.inputs import StoredRun
from qubo_portfolio.evaluation.export import METHODS, PREDICTORS
from qubo_portfolio.evaluation.paper import decision_times, device_check, energy_examples, figures, maximum_regret, reachable, setup_numbers
from qubo_portfolio.evaluation.paper.inputs import SPLITS, Inputs
from qubo_portfolio.evaluation.paper.style import CHOSEN, LAYOUTS, MAIN
from qubo_portfolio.evaluation.results.run import LIVE
from qubo_portfolio.fitting.selection import select
from qubo_portfolio.scheduling.problem import Call, Plan, plan_of

HERE = Path(__file__).parent
FROM_THE_PAPER = {   # results of the paper that are read and not made again
    "tie order": paths.OUTPUTS / "stored/main/test",                       # tie_order.paper_order, one row of the table of bootstrap groups
    "reuse of draws": paths.STUDIES / "reuse_of_draws/test/batches.csv",   # five numbers
    "device shifts": paths.DEVICE_CHECKS / "2026-12-06/bias_summary.csv",  # one number: whether the intervals contain zero
    "readings of Módos et al.": paths.MODOS / "validation/jobs.csv.gz"}    # one number: which reading had the lowest loss
DEVICE_CHECKS = ("2026-12-06", "2026-12-18_tabu")
FOREST, LOCAL_SEARCH = PREDICTORS["forest"], "cp_Et"   # the chosen method's names in the measured decision times
LOST = ("nqa_01205", "SA/CPU")   # the live job without draws and its only call's configuration


def arguments(description: str | None) -> argparse.Namespace:
    """results, out, workers."""
    a = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("results", type=Path, help="results/<version>, with main, double_load, oracle, objectives and live")
    a.add_argument("--out", type=Path, help="the report's folder; without it <results>/paper")
    a.add_argument("--workers", type=int, default=4)
    args = a.parse_args()
    args.results = args.results.resolve()
    args.out = (args.out or args.results / "paper").resolve()
    return args


@dataclass(frozen=True)
class Models:
    """The models a version planned with: its own where it trained them, else the paper's."""
    folder: Path
    features: Path        # the folder of the features they read
    recipes: Path         # the static portfolio's
    trials: int           # of the forest's search
    leaf: int             # the smallest leaf it chose

    @property
    def shown(self) -> str:
        return "models (trained again)" if self.folder != paths.MODELS else "processed/models, processed/performance_models/build/tuning, evidence/baselines"


def models(results: Path) -> Models:
    own = results / "models"
    if own.is_dir():
        settings = json.loads((own / "tuning/settings.json").read_text())
        return Models(own, results / "features", own / "static_portfolio/recipes.csv", len(read_exact(own / "tuning/forest.csv")), int(settings["leaf_size"]))
    tuned = json.loads((paths.BUILD_CONFIG.parent / "tuning/selection.json").read_text())["models"][FOREST]
    return Models(paths.MODELS, paths.FEATURES, paths.BASELINES / "test/choice.csv", int(tuned["n_trials"]), int(tuned["selected"]["values"]["min_samples_leaf"]))


def test_run(m: Models) -> StoredRun:
    """The test split as this version planned it."""
    return StoredRun("test", m.folder, m.features)


def pools() -> dict[str, str]:
    """instance -> mqlib or generated."""
    return {n: r["pool"] for n, r in datasets.instances().items()}


def maximum_regrets(x: Inputs, best: reachable.Reachable) -> pd.DataFrame:
    """The main table's methods."""
    chosen = cast(pd.DataFrame, x.jobs.loc[x.jobs.policy == METHODS[CHOSEN].id])
    return maximum_regret.batch_regrets(x.jobs, reachable.of_jobs(best, chosen), {m: METHODS[m] for m in MAIN})


def with_planned_times(run: StoredRun, calls: pd.DataFrame) -> pd.DataFrame:
    """The calls with `planned_ms`, their predicted times with margins."""
    everyone = {x: run.batch_of(x, run.names, 0, 0) for x in calls.layout.unique()}
    ms = [everyone[x].planned_ms(run.position[n], Call(int(d), c, int(N))) for x, n, d, c, N in zip(calls.layout, calls.instance, calls.device, calls.configuration, calls.N)]
    return calls.assign(planned_ms=ms)


def plans(calls: pd.DataFrame) -> dict[tuple[str, int, int], Plan]:
    """{(layout, deadline, batch): the plan}."""
    lists: dict[tuple[str, int, int], dict[str, list[Call]]] = {}
    for layout, B, b, instance, device, configuration, N in zip(calls.layout, calls.deadline_ms, calls.batch, calls.instance, calls.device, calls.configuration, calls.N):
        lists.setdefault((layout, B, b), {}).setdefault(instance, []).append(Call(int(device), configuration, int(N)))
    return {batch: plan_of(x) for batch, x in lists.items()}


def decisions() -> pd.DataFrame:
    """The chosen method's measured decisions, each alone on the machine."""
    x = read_exact(paths.RUN / "test/decision_cost/decisions.csv")
    return x.loc[(x.model == FOREST) & (x.policy == LOCAL_SEARCH)]


def late_decisions(run: StoredRun, calls: pd.DataFrame, measured: pd.DataFrame) -> pd.DataFrame:
    """Every measured decision's plan started when the decision really ended: layout, deadline_ms, batch, shortened, lost
    (decision_times.Delayed)."""
    planned, rows = plans(calls), []
    for layout, b, B, charged, took in zip(measured.layout, measured.batch, measured.budget_ms, measured.D_hat_ms, measured.D_star_ms):
        batch = run.batch(layout, B, int(b), float(B) - charged)
        d = decision_times.delayed(planned[layout, int(B), int(b)], batch, run.measured(batch), took)
        rows.append((layout, int(B), int(b), d.shortened, d.lost))
    return pd.DataFrame(rows, columns=pd.Index(["layout", "deadline_ms", "batch", "shortened", "lost"]))


def figure_1(run: StoredRun, calls: pd.DataFrame) -> tuple[tuple[str, ...], float, list[figures.Bar]]:
    """(the batch's jobs, its charged decision time, the calls of its plan)."""
    layout, B, b = figures.PLAN_BATCH
    batch = run.batch(layout, B, b, run.planning_ms(B, FOREST, LOCAL_SEARCH, layout, b))
    of_batch = calls.loc[(calls.layout == layout) & (calls.deadline_ms == B) & (calls.batch == b)]
    return batch.jobs, batch.decision_ms, figures.plan_bars(plans(of_batch)[layout, B, b], batch)


def energies(run: StoredRun) -> pd.DataFrame:
    """The energy examples from the live run that started the devices at the charged decision time."""
    bounds, found = {n: gap.bound(run.pool[n], n) for n in run.names}, {}
    for name, folder in energy_examples.FOLDERS.items():
        path = paths.RAW / "live" / LIVE["preplanned"] / "test" / folder
        found[name] = energy_examples.pooled_energies(path, live.read_plan(path, run.batch_of)[1], energy_examples.JOBS, bounds)
    return energy_examples.examples(found, {j: bounds[j][1] for j in energy_examples.JOBS})


def device_checks() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(summary, tests) of device_check.compare for the check of three algorithms and for tabu's, by (check, algorithm, run[, metric])."""
    found = {d: device_check.compare(read_exact(paths.DEVICE_CHECKS / d / "points.csv.gz")) for d in DEVICE_CHECKS}
    return pd.concat([s for s, _ in found.values()]), pd.concat([t for _, t in found.values()])


def metadata(pool: str) -> pd.DataFrame:
    return read_exact(paths.RAW / f"instances/metadata/{pool}.csv").set_index("instance")


def _batch_counts(description: str, factor: int, layouts: list[str]) -> dict[str, dict[str, int]]:
    sizes = {x: factor * len(portfolio.layouts()[x]) for x in layouts}
    return {s: {x: len(batches.stored(description, s, k)) for x, k in sizes.items()} for s in SPLITS}


def setup(x: Inputs, m: Models) -> setup_numbers.Setup:
    master, paper, generated = datasets.instances(), datasets.names("paper"), metadata("generated")
    forest, knn = (np.load(m.folder / f"performance/{name}.npz") for name in ("forest", "knn"))
    trace = np.load(paths.FIGURE_TRACES / "sa" / f"{figures.TRACE_INSTANCE[1]}.npy", mmap_mode="r")
    return setup_numbers.Setup(
        pd.DataFrame([master[n] for n in paper]), generated.loc[generated.index.intersection(paper)], datasets.names("live"),
        _batch_counts("batches", 1, list(LAYOUTS)), _batch_counts("double_batches", 2, list(double_load.LAYOUTS)), select(x.validation_batches).ranks,
        read_exact(m.recipes).recipe.to_list(), m.trials, m.leaf, len(forest["train_leaves"]), int(knn["k"]), m.shown, trace.shape[1],
        figures.TRACE_INSTANCE[1], len(trace) - 1)
