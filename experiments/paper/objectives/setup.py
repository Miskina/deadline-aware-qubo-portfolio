"""The setup of the objectives study (paper, App. C "Planning objective and number of calls"; design note 24): the batches, and the rows compared,
each a planner and whether the search's own time is charged. The names are the stored files'. Every row starts from the same
water-filling plan, given as `start`."""
from dataclasses import dataclass
from pathlib import Path

from qubo_portfolio import paths
from qubo_portfolio.evaluation.results.validation import THREE, Batches, planned
from qubo_portfolio.prediction.performance.average_profile import average_state
from qubo_portfolio.scheduling.local_search import ExpectedMax, job_state
from qubo_portfolio.scheduling.objectives import MaxExpected, ObjectiveSearch
from qubo_portfolio.scheduling.problem import Batch, Plan, Planned, Planner, Prediction

HERE = Path(__file__).parent
STUDY, SPLIT = "objectives", "validation"
WORKLOADS = (1, 2)      # jobs per device
LAYOUTS = THREE
CHARGE = paths.EVIDENCE / "larger_batches/decision_time/charge.csv"   # decision times measured at both batch sizes


@dataclass(frozen=True)
class Row:
    objective: str           # "largest": E[max Z]; "mean": max E[Z]; "average": the regret on the average profile
    one_call: bool = False
    tie_step: bool = False
    charged: bool = True     # False: the devices' time is longer by the measured search time, as if the search were free


ROWS: dict[str, Row] = {
    "1 E[max] several": Row("largest"),
    "2 E[max] one": Row("largest", one_call=True),
    "3 A several plain": Row("mean"),
    "4 A several": Row("mean", tie_step=True),
    "5 A one": Row("mean", one_call=True, tie_step=True),
    "6 B several": Row("average", tie_step=True),
    "7 B one": Row("average", one_call=True, tie_step=True),
    "4f A several, search free": Row("mean", tie_step=True, charged=False),
    "6f B several, search free": Row("average", tie_step=True, charged=False),
}
CHOSEN = next(iter(ROWS))

PAIRS: list[tuple[str, str, str]] = [   # what, row, minus row
    ("coupling across jobs", "4 A several", CHOSEN), ("  same, plain", "3 A several plain", CHOSEN),
    ("  same, one call", "5 A one", "2 E[max] one"), ("uncertainty within a job", "6 B several", "4 A several"),
    ("  same, one call", "7 B one", "5 A one"), ("both", "6 B several", CHOSEN),
    ("several calls, E[max]", CHOSEN, "2 E[max] one"), ("several calls, A", "4 A several", "5 A one"),
    ("several calls, B", "6 B several", "7 B one"), ("tie rule", "3 A several plain", "4 A several"),
    ("A, search free", "4f A several, search free", CHOSEN), ("B, search free", "6f B several, search free", CHOSEN)]


class Given(Planner):
    """A start that is already planned."""

    name = "given"

    def __init__(self, plan: Plan) -> None:
        self.given = plan

    def plan(self, batch: Batch, prediction: Prediction) -> Planned:
        return Planned(self.given, float("nan"))


def planner(row: Row, start: Plan) -> ObjectiveSearch:
    return ObjectiveSearch(Given(start), ExpectedMax() if row.objective == "largest" else MaxExpected(),
                           average_state if row.objective == "average" else job_state, row.one_call, row.tie_step)


def all_batches() -> Batches:
    return {**planned("batches", SPLIT, 1, LAYOUTS), **planned("double_batches", SPLIT, 2, LAYOUTS)}
