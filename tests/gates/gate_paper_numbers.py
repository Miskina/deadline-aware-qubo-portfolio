"""Gate of the numbers printed in the paper's text (design note 26): each computed from stored results and written as printed.

    .venv/bin/python tests/gates/gate_paper_numbers.py [--list FILE]     --list: also write the list as markdown

That the printed strings stand where the list says is checked against the paper's sources by migration/gates/gate_paper_text.py.
Not here: the numbers of the objectives study (gate_objectives)."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from gate_paper_tables import chosen_rows, live_examples, replay_late  # noqa: E402
from paper_inputs import Names, Tally, pools, simulated  # noqa: E402

from qubo_portfolio import paths  # noqa: E402
from qubo_portfolio.data import batches, datasets, portfolio  # noqa: E402
from qubo_portfolio.evaluation import double_load  # noqa: E402
from qubo_portfolio.evaluation.export import METHODS  # noqa: E402
from qubo_portfolio.evaluation.paper import device_check, figures, measured_numbers, setup_numbers, simulated_numbers  # noqa: E402
from qubo_portfolio.evaluation.paper.numbers import listed  # noqa: E402
from qubo_portfolio.evaluation.paper.style import CHOSEN, LAYOUTS  # noqa: E402
from qubo_portfolio.fitting.selection import select  # noqa: E402

LOST = ("nqa_01205", "SA/CPU")   # the live job without draws and its only call's configuration


def batch_counts(description, factor, layouts):
    sizes = {x: factor * len(portfolio.layouts()[x]) for x in layouts}
    return {s: {x: len(batches.stored(description, s, k)) for x, k in sizes.items()} for s in common.SPLITS}


def setup(x):
    master = datasets.instances()
    generated = common.read_csv(paths.RAW / "instances/metadata/generated.csv").set_index("instance")
    paper = datasets.names("paper")
    models = {m: np.load(paths.PERFORMANCE_MODELS / f"{m}.npz") for m in ("forest", "knn")}
    trace = np.load(paths.FIGURE_TRACES / "sa" / f"{figures.TRACE_INSTANCE[1]}.npy", mmap_mode="r")
    return setup_numbers.Setup(
        pd.DataFrame([master[n] for n in paper]), generated.loc[generated.index.intersection(paper)], datasets.names("live"),
        batch_counts("batches", 1, LAYOUTS), batch_counts("double_batches", 2, double_load.LAYOUTS), select(x.validation_batches).ranks,
        common.read_csv(paths.BASELINES / "test/choice.csv").recipe.to_list(),
        json.loads((paths.BUILD_CONFIG.parent / "tuning/selection.json").read_text())["models"], len(models["forest"]["train_leaves"]),
        int(models["knn"]["k"]), trace.shape[1], figures.TRACE_INSTANCE[1], len(trace) - 1)


def collect():
    x, run = simulated(), common.Run("test")
    s = setup(x)
    decisions = chosen_rows(paths.RUN / "test/decision_cost/decisions.csv")
    layout, B, b = figures.PLAN_BATCH
    checks = [device_check.compare(common.read_csv(paths.DEVICE_CHECKS / d / "points.csv.gz")) for d in ("2026-12-06", "2026-12-18_tabu")]
    return [
        *setup_numbers.numbers(s),
        *simulated_numbers.numbers(x, pools(), double_load.decision_ms(common.read_csv(paths.DOUBLE_LOAD / "decision_time/charge.csv")),
                                   tuple(s.single["test"][k] for k in double_load.LAYOUTS)),
        *simulated_numbers.single_call_numbers(common.read_csv(paths.PAPER_FIGURES / "Figure_11_single_call_winners.csv")),
        *simulated_numbers.modos_numbers(common.read_csv(paths.MODOS / "validation/jobs.csv.gz"), common.references(Names("validation"))),
        *measured_numbers.live_numbers(measured_numbers.read_live(), float(run.F[run.position[LOST[0]], run.configurations.index(LOST[1])])),
        *measured_numbers.decision_numbers(decisions, replay_late(run, x.calls, decisions).values(), B - run.planning_ms(B, "et_q_plain", "cp_Et", layout, b)),
        *measured_numbers.device_numbers(pd.concat([s for s, _ in checks]), pd.concat([t for _, t in checks]), common.read_csv(paths.DEVICE_CHECKS / "2026-12-06/bias_summary.csv")),
        *measured_numbers.reuse_numbers(common.read_csv(paths.STUDIES / "reuse_of_draws/test/batches.csv"), len(x.losses)),
        *measured_numbers.energy_numbers(live_examples(run)),
        *measured_numbers.oracle_numbers(common.read_csv(paths.ORACLE / "test/batches.csv")),
        *measured_numbers.family_numbers(x.jobs.loc[x.jobs.policy == METHODS[CHOSEN].id])]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--list", type=Path)
    args = a.parse_args()
    t0, tally = time.perf_counter(), Tally(shown=50)
    numbers = collect()
    for n in numbers:
        tally.check(f"printed in {n.file}", n.ours, n.printed, n.quote)
    ok = tally.close("PAPER NUMBERS")
    if args.list:
        args.list.write_text(listed(numbers))
    print(f"{len(numbers)} numbers, {time.perf_counter() - t0:.0f} s")
    return not ok


if __name__ == "__main__":
    sys.exit(main())
