"""Gate of the paper's tables (design note 26): every table file of the paper written again from stored results and compared line by
line, exact; the typed tables (more jobs, bootstrap groupings) cell by cell.

    .venv/bin/python tests/gates/gate_paper_tables.py

Batch losses from the 29 methods at full precision, the oracle's stored losses, the run's decision times; the decision table and the late
decisions run again from the stored plans; the energy examples from the live run's energies; the device check from its stored points.
Not here: the live table (gate_live), the objectives table (gate_objectives)."""
import sys
import time
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from paper_inputs import Tally, printed, simulated  # noqa: E402

from qubo_portfolio import gap, paths  # noqa: E402
from qubo_portfolio.data import datasets, portfolio  # noqa: E402
from qubo_portfolio.evaluation import double_load, live  # noqa: E402
from qubo_portfolio.evaluation.paper import (comparison_tables, contrasts, decision_times, device_check, energy_examples, instance_table,  # noqa: E402
                                             maximum_regret)
from qubo_portfolio.evaluation.paper.style import CHOSEN, DEADLINES, GREEDY, KNN, WATER_FILLING  # noqa: E402
from qubo_portfolio.evaluation.statistics import weighting  # noqa: E402
from qubo_portfolio.fitting.selection import select  # noqa: E402
from qubo_portfolio.scheduling.problem import Batch, Call, plan_of  # noqa: E402

MORE_JOBS = {   # appendix/c-results.tex, tab:more-jobs, in the order of double_load's methods
    "validation": ["3.158 1.017 0.468 0.385 0.325", "1.948 1.170 0.933 0.933 0.911", "9.924 1.835 1.099 1.023 0.752",
                   "1.072 0.372 0.320 0.266 0.215", "0.837 0.308 0.211 0.164 0.132", "0.707 0.309 0.206 0.176 0.130"],
    "test": ["3.387 1.212 0.619 0.517 0.398", "1.902 1.164 1.020 0.936 0.927", "6.001 3.458 1.122 0.977 0.681",
             "0.793 0.514 0.378 0.319 0.253", "1.122 0.600 0.373 0.309 0.254", "0.886 0.450 0.357 0.263 0.205"]}
GROUPINGS = {   # appendix/c-results.tex, tab:bootstrap-groups: lower ends in thousandths of a percentage point
    "family, chosen": "-8.67 -29.98 -2.11 -1.85 -0.39", "family, comparator": "-8.60 -18.84 -1.47 1.63 2.65",
    "instance, chosen": "6.61 -21.43 -4.07 -0.91 -0.01", "batch": "27.02 -0.56 -1.77 1.52 0.89",
    "all families": "25.23 1.35 5.37 12.88 12.01"}
GROUPED = ((GREEDY, 500), (WATER_FILLING, 500), (KNN, 1000), (KNN, 2000), (KNN, 3000))


def chosen_rows(path):
    x = common.read_csv(path)
    return x.loc[(x.model == "et_q_plain") & (x.policy == "cp_Et")]


def replay_late(run, calls, decisions):
    """{(layout, batch, deadline): Delayed} of the measured decisions: the stored plans started when the decision really ended."""
    at = {(layout, B, b): g for (layout, B, b), g in calls.groupby(["layout", "deadline_ms", "batch"])}
    out = {}
    for layout, b, B, charged, measured in zip(decisions.layout, decisions.batch, decisions.budget_ms, decisions.D_hat_ms, decisions.D_star_ms):
        batch = run.batch(layout, B, int(b), float(B) - charged)
        lists = {}
        for instance, device, configuration, N in at[layout, int(B), int(b)][["instance", "device", "configuration", "N"]].itertuples(index=False):
            lists.setdefault(instance, []).append(Call(int(device), configuration, int(N)))
        out[layout, int(b), int(B)] = decision_times.delayed(plan_of(lists), batch, run.measured(batch), measured)
    return out


def live_examples(run):
    """The energy examples from the live run of 16 December."""
    def batch_of(layout, jobs, deadline_ms, planning_ms):
        rows = [run.position[n] for n in jobs]
        return Batch(jobs, run.layouts[layout], tuple(run.configurations), portfolio.accepts(layout), run.F_hat[rows], run.s_hat[rows],
                     run.margins, run.granularity, run.v0[rows], deadline_ms, planning_ms)
    bounds = {n: gap.bound(run.pool[n], n) for n in run.names}
    pools = {}
    for name, folder in energy_examples.FOLDERS.items():
        path = paths.RAW / "live/2026-12-16/test" / folder
        pools[name] = energy_examples.pooled_energies(path, live.read_plan(path, batch_of)[1], energy_examples.JOBS, bounds)
    return energy_examples.examples(pools, {j: bounds[j][1] for j in energy_examples.JOBS})


def main():
    t0, tally = time.perf_counter(), Tally()
    x = simulated()
    T = x.losses
    print(f"{len(T)} test observations, {time.perf_counter() - t0:.0f} s", flush=True)
    overhead, features = (common.read_csv(paths.RUN / f) for f in ("overhead_plan.csv", "batch_features.csv"))
    single = T.loc[:, list(double_load.MAIN_TABLE)]
    run = common.Run("test")
    decisions = chosen_rows(paths.RUN / "test/decision_cost/decisions.csv")
    device = {d: common.read_csv(paths.DEVICE_CHECKS / d / "points.csv.gz") for d in ("2026-12-06", "2026-12-18_tabu")}
    compared = {d: device_check.compare(p) for d, p in device.items()}
    build = {s: datasets.split("paper", s) for s in ("train", "validation", "test")}
    meta = {p: common.read_csv(paths.RAW / f"instances/metadata/{p}.csv").set_index("instance") for p in ("mqlib", "generated")}
    examples = live_examples(run)

    tables = {
        "main_rows": lambda: comparison_tables.main(T, comparison_tables.decision_ranges(overhead, features, x.picks)),
        "load_rows": lambda: comparison_tables.load(double_load.load_table(single, x.double["test"])),
        "policies_rows": lambda: comparison_tables.policies(T),
        "contrasts_rows": lambda: comparison_tables.contrasts(T, x.families),
        "layouts_rows": lambda: comparison_tables.layouts(T),
        "layouts_ci_rows": lambda: comparison_tables.layout_differences(T),
        "distribution_rows": lambda: comparison_tables.distribution(T),
        "joint_rows": lambda: comparison_tables.one_call(T, x.families),
        "start_rows": lambda: comparison_tables.starts(T),
        "selection_ranks": lambda: comparison_tables.selection(select(x.validation_batches).ranks),
        "regret_rows": lambda: maximum_regret.table(x.regrets),
        "decision_final": lambda: decision_times.table(decisions),
        "energy_examples": lambda: energy_examples.table(examples),
        "instances": lambda: instance_table.table(build, meta["mqlib"], meta["generated"]),
        "device_check": lambda: device_check.table(pd.concat([s for s, _ in compared.values()]))}
    for name, write in tables.items():
        tally.lines(f"tables/{name}.tex, lines", write().splitlines(), printed(name))

    for split, rows in MORE_JOBS.items():
        M = weighting.layout_mean(x.double[split])
        for m, row in zip(double_load.MAIN_TABLE, rows):
            for B, cell in zip(DEADLINES, row.split()):
                tally.check("tab:more-jobs, cells", f"{M.at[B, m]:.3f}", cell, f"{split} {m} {B}")
    found = [contrasts.by_grouping(T, x.jobs, m, CHOSEN, B) for m, B in GROUPED]
    for grouping, row in GROUPINGS.items():
        for (m, B), f, cell in zip(GROUPED, found, row.split()):
            low = f[grouping][0]
            tally.check("tab:bootstrap-groups, cells (through the study's six decimals)", f"{1000 * float(f'{low:.6f}'):.2f}", cell, f"{grouping}, {m} {B}")
            if f"{1000 * low:.2f}" != cell:
                tally.notes.append(f"tab:bootstrap-groups, {grouping}, {m} at {B} ms: printed {cell}, rounded twice; the value is {1000 * low:.6f}")
    tally.check("tab:bootstrap-groups, every upper end positive", all(i[1] > 0 for f in found for i in f.values()), True)

    stored = common.read_csv(paths.ENERGY_EXAMPLES).set_index("job")
    for job in stored.index:
        for c in energy_examples.COLUMNS:
            tally.check("energy_examples.csv, values", examples.at[job, c], stored.at[job, c], f"{job} {c}")
    late, replay = replay_late(run, x.calls, decisions), chosen_rows(paths.RUN / "test/quantities/overrun.csv")
    for layout, b, B, shortened, lost in zip(replay.layout, replay.batch, replay.budget_ms, replay.lost_sweep, replay.no_read):
        d = late[layout, int(b), int(B)]
        tally.check("late decisions run again: calls shortened, jobs without draws", (d.shortened, d.lost), (int(shortened), int(lost)), f"{layout} {b} {B}")
    for date, (summary, tests) in compared.items():
        want = common.read_csv(paths.DEVICE_CHECKS / date / "summary.csv").set_index(["algorithm", "run"])
        for key, r in summary.iterrows():
            for c in summary.columns:
                tally.check("device check: summary.csv", r[c], want.at[key, c], f"{date} {key} {c}")
        want = common.read_csv(paths.DEVICE_CHECKS / date / "tests.csv").set_index(["algorithm", "run", "metric"])
        for key, r in tests.iterrows():
            for c in tests.columns:
                tally.check("device check: tests.csv", r[c], want.at[key, c], f"{date} {key} {c}")
    ok = tally.close("PAPER TABLES")
    print(f"{time.perf_counter() - t0:.0f} s")
    return not ok


if __name__ == "__main__":
    sys.exit(main())
