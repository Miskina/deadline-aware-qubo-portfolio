"""The features of one problem in memory: every group is computed once, and each model picks its columns (columns.py)."""
from collections.abc import Callable, Sequence

from . import graph, groups
from .groups import Values
from .hot_share import hot_share
from .problem import Problem

GROUPS: dict[str, Callable[[Problem], Values]] = {
    "size": lambda p: groups.size(p.form),
    "graph": lambda p: graph.couplings(p.form),                          # GRAPH and SPECTRAL
    "linear_terms": lambda p: groups.linear_terms(p.form),
    "coefficients": lambda p: groups.coefficients(p.form),
    "bound": lambda p: groups.bound(p.form),
    "graph_with_linear_terms": lambda p: graph.with_linear_terms(p.form),
    "hot_share": hot_share,
}
PERFORMANCE = ("size", "graph", "linear_terms", "coefficients", "bound")     # what the forest and the kNN read
CALL_TIMES = ("graph_with_linear_terms", "hot_share")                        # what the call-time models read


def extract(problem: Problem, wanted: Sequence[str] = tuple(GROUPS)) -> Values:
    """{column: value} of the wanted groups."""
    return {column: value for group in wanted for column, value in GROUPS[group](problem).items()}
