"""The setup of the main comparison (paper, Sec. 6 and App. C): the batches, and for each of the 29 methods its planner, the prediction it
plans on, the measured decision time it is charged, and the order in which its values are read. The names are the paper's export
(evaluation.export.METHODS); the measured times have the run's names (a predictor's, then a planner's)."""
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from qubo_portfolio.data import portfolio
from qubo_portfolio.evaluation.export import ALGORITHMS, METHODS, PREDICTORS
from qubo_portfolio.evaluation.results.run import STUDY
from qubo_portfolio.evaluation.results.validation import LAYOUTS, Batches, planned
from qubo_portfolio.scheduling.baselines import (AlgorithmQueue, GreedyStart, HardwareAwareGreedy, JobByJob, Modos, OwnEnd, PairsFirst, Recipe,
                                                 StaticPortfolio)
from qubo_portfolio.scheduling.local_search import LocalSearch
from qubo_portfolio.scheduling.problem import Planner
from qubo_portfolio.scheduling.starts import FirstPass, empty_start
from qubo_portfolio.scheduling.waterfill import WaterFilling

HERE = Path(__file__).parent
SPLITS = ("validation", "test")
ENERGY_FIRST, GAP_FIRST = "energy_first", "gap_first"   # one-call plans; local searches and the static portfolio
TIMING_CALL, MEAN_SEARCH = ("", "timing"), ("", "mean_search")   # charged from parts of several measured times


@dataclass(frozen=True)
class Known:
    """What some planners are given in a batch besides the predictions."""
    own_end: OwnEnd               # (job, configuration) -> the last count of the job's own profile: greedy, job by job and the queues of the
                                  # paper's run plan no longer calls than it (it is measured data, so a real scheduler would not have it)
    couplings: Mapping[str, int]  # job by job takes the jobs with more couplings first
    recipe: Recipe                # the static portfolio's at this layout and deadline
    caps: Mapping[str, int]       # the static portfolio's longest calls
    greedy_ms: float              # the devices' time when greedy is planned alone: the greedy start is made at it


@dataclass(frozen=True)
class Method:
    planner: Callable[[Known], Planner]
    predictor: str                # forest, knn or training_mean; "" reads none
    decision: tuple[str, str]     # whose measured decision time
    order: str
    single_values: bool = False   # plans on one predicted value per configuration, of the longest call that fits


def _methods() -> dict[str, Method]:
    out = {"static_portfolio": Method(lambda k: StaticPortfolio(k.recipe, k.caps), "", TIMING_CALL, GAP_FIRST)}
    for p, own in PREDICTORS.items():
        out[f"water_filling+{p}"] = Method(lambda k: WaterFilling(), p, (own, "minmax_wf"), ENERGY_FIRST)
        out[f"greedy+{p}"] = Method(lambda k: HardwareAwareGreedy(k.own_end), p, (own, "greedy"), ENERGY_FIRST, True)
        out[f"independent_by_size+{p}"] = Method(lambda k: JobByJob(k.couplings, k.own_end), p, (own, "indep_size"), ENERGY_FIRST, True)
    for p in ("forest", "knn"):
        water_filling, search = (PREDICTORS[p], "minmax_wf"), (PREDICTORS[p], "cp_Et")
        out[f"pairs_first_quality+{p}"] = Method(lambda k: PairsFirst(), p, water_filling, ENERGY_FIRST)
        out[f"pairs_first_modos+{p}"] = Method(lambda k: Modos(), p, water_filling, ENERGY_FIRST)
        out[f"copies+{p}"] = Method(lambda k: LocalSearch(), p, search, GAP_FIRST)
        out[f"copies_no_transfer+{p}"] = Method(lambda k: LocalSearch(transfer=False), p, (PREDICTORS[p], "cp_E"), GAP_FIRST)
        out[f"copies_from_empty+{p}"] = Method(lambda k: empty_start(), p, search, GAP_FIRST)
        out[f"copies_from_greedy+{p}"] = Method(lambda k: LocalSearch(GreedyStart(HardwareAwareGreedy(k.own_end), k.greedy_ms)), p, search, GAP_FIRST, True)
        out[f"copies_first_pass+{p}"] = Method(lambda k: FirstPass(), p, search, GAP_FIRST)
    out["copies+training_mean"] = Method(lambda k: LocalSearch(), "training_mean", MEAN_SEARCH, GAP_FIRST)
    singles = portfolio.singles()
    for a in ALGORITHMS:
        out[f"queue+{a}"] = Method(lambda k, a=a: AlgorithmQueue(a, singles[a], k.own_end), "", (f"single_{a}", "queue"), ENERGY_FIRST)
    return {name: out[name] for name in METHODS}


ROWS: dict[str, Method] = _methods()


def all_batches(split: str) -> Batches:
    return planned("batches", split, 1, LAYOUTS)
