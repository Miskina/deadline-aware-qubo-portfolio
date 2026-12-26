"""The setup of the study with twice as many jobs as devices (paper, Sec. 6 "Decision overhead and batch size", App. C): the main table's six
methods as in the main comparison, on batches of two jobs per device, with the decision times measured at that size and the static
portfolio chosen on training batches of that size."""
from pathlib import Path

from experiments.paper.main import setup as main
from qubo_portfolio import paths
from qubo_portfolio.evaluation import double_load
from qubo_portfolio.evaluation.export import MAIN_TABLE
from qubo_portfolio.evaluation.results.validation import Batches, planned

HERE = Path(__file__).parent
CODE = (HERE, main.HERE)
STUDY, SPLITS, LAYOUTS = "double_load", main.SPLITS, double_load.LAYOUTS
CHARGE = paths.DOUBLE_LOAD / "decision_time/charge.csv"
ROWS: dict[str, main.Method] = {name: main.ROWS[name] for name in MAIN_TABLE}


def all_batches(split: str) -> Batches:
    return planned("double_batches", split, double_load.FACTOR, LAYOUTS)
