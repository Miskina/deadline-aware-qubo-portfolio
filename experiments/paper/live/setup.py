"""The setup of the live runs (paper, Sec. 6 "Live execution"): plans sent to the devices in December 2026, on three layouts, both splits.

preplanned   16 December: four methods planned beforehand, the devices started at the charged decision time
on_clock     17 December: the chosen method, the decision made within the deadline

Of every plan there are two results: what the devices returned (run live_<date>) and the simulation of the same plan from the same start (run
live_<date>_simulated). Nothing is planned here, and no device is used: the plans are those sent, in every version, also when the models
are trained again."""
from pathlib import Path

from qubo_portfolio.evaluation.export import METHODS, run_policy
from qubo_portfolio.evaluation.results.run import LIVE, LIVE_METHODS
from qubo_portfolio.evaluation.results.validation import THREE, Batches, planned

HERE = Path(__file__).parent
STUDY, SPLITS = "live", ("validation", "test")
CHOSEN = METHODS["copies+forest"].id
POLICY = {**{name: run_policy(*pair).id for name, pair in LIVE_METHODS.items()}, "static x recipe": METHODS["static_portfolio"].id}   # names in the plans
SENT = {"preplanned": tuple(POLICY.values()), "on_clock": (CHOSEN,)}
RUNS = {p: (f"live_{date}", f"live_{date}_simulated") for p, date in LIVE.items()}


def all_batches(split: str) -> Batches:
    return planned("live", split, 1, THREE)
