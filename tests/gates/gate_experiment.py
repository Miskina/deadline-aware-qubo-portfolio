"""Gate of an experiment run as a workflow: only files are compared, nothing is planned and no experiment is imported.

    python tests/gates/gate_experiment.py objectives results/stored results/paper_quick

new = stored   every column of the batch, job and extra tables that the stored results have, every row, exact (search times are
               measurements: the new run has none); a value the stored results should have and do not is a failure
calls          `main`, `oracle`: every plan that is stored, call by call
records        no file of either version differs from the one its manifest names, back to the data index
paper          the report made from the stored results is the stored one, and its table has the paper's digits; so, by the first check, has
               the report made from the new results"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from qubo_portfolio import paths
from qubo_portfolio.data.tables import read_exact
from qubo_portfolio.evaluation.experiment.provenance import trace
from qubo_portfolio.evaluation.export import METHOD_OF, METHODS, run_policy
from qubo_portfolio.evaluation.results import write
from qubo_portfolio.evaluation.results.tables import JOB, RESULT

SPLITS = {"objectives": ("validation",), "main": ("validation", "test"), "double_load": ("validation", "test"), "oracle": ("test",), "live": ("validation", "test")}
MEASURED = {"search_ms"}
CALL = ["device", "configuration", "planned"]

# The columns that the paper's stored results do not have, or only for some policies: {table: {column: the policies that have it}}. Every
# other column must be there for every policy, so a value that is missing where one is expected is a failure.
ONE_CALL = {p.id for m, p in METHODS.items() if p.planner in ("water_filling", "greedy", "independent_by_size", "pairs_first_quality", "queue")}
IN_RUN = ONE_CALL | {METHODS[f"{m}+{p}"].id for m in ("copies", "copies_no_transfer") for p in ("forest", "knn")}
SEARCH = {p.id for p in METHODS.values() if p.planner == "local_search" and p.predictor != "training_mean"}
NOT_MODOS = {p.id for p in METHODS.values() if p.planner != "pairs_first_modos"}
NO_COUNTS = dict.fromkeys(("regret", "launched_calls", "read_calls", "resized", "fallback", "source_order"), set())
STORED = {
    "oracle": {"batches": {"max_regret": set()}, "jobs": {"regret": set(), "source_order": set()}},
    "live": {"batches": dict.fromkeys(("max_regret", "planning_ms", "calls", "fallbacks"), set()), "jobs": {**NO_COUNTS, "planned_calls": set(), "best": set(), "random": set()}},
    "double_load": {"batches": {"max_regret": set(), "planning_ms": set(), "fallbacks": set()}, "jobs": NO_COUNTS},
    "objectives": {"batches": {"max_regret": set(), "fallbacks": set()},
                   "jobs": NO_COUNTS},
    "main": {"batches": {"planning_ms": IN_RUN, "fallbacks": IN_RUN, "calls": NOT_MODOS},
             "jobs": {"planned_calls": NOT_MODOS, "read_calls": IN_RUN, "fallback": IN_RUN, "launched_calls": ONE_CALL, "resized": ONE_CALL},
             "extra": {"predicted": SEARCH, "steps": SEARCH, "moves": SEARCH & IN_RUN, "transfers": SEARCH & IN_RUN}}}
NOT_NEW = {"live": {"source_order"}, "main": {"source_order",             # the place in the paper's files: the new results have no such file
                    "regret", "max_regret"}}    # against the best possible plan, which this experiment does not compute: NOT COMPARED here
ORACLE = "planner=oracle;timing=measured"
PLANS = {   # the policies whose plans are stored, and those of them stored as launched and read too
    "main": (NOT_MODOS - (SEARCH - IN_RUN), ONE_CALL),
    "oracle": ({ORACLE}, {ORACLE})}


class Checks:
    def __init__(self) -> None:
        self.failed = 0

    def __call__(self, what: str, wrong: int, n: int, first: object = "") -> None:
        self.failed += wrong > 0 or n == 0
        print(f"  {what:58s} {n - wrong:>8d} / {n:<8d}" + (f"  FIRST DIFFERENCE: {first}" if wrong else ""), flush=True)

    def lines(self, what: str, mine: list[str], theirs: list[str]) -> None:
        differ = [(a, b) for a, b in zip(mine, theirs) if a.rstrip() != b.rstrip()]
        self(what, len(differ) + abs(len(mine) - len(theirs)), max(len(mine), len(theirs)), differ[:1] or "the number of lines")


def missing(t: pd.DataFrame, columns: list[str], stored: dict[str, set[str]]) -> list[str]:
    """Where a column has a value for a policy that should have none, or none in a row that should."""
    out = []
    for c in columns:
        expected = t.policy.isin(stored[c]) if c in stored else pd.Series(True, t.index)
        if bool((t[c].notna() != expected).any()):
            out.append(f"{c}: {sorted(t.policy[t[c].notna() != expected].unique())[:2]}")
    return out


def same_tables(check: Checks, paper: Path, new: Path, stored: dict[str, dict[str, set[str]]], skip: set[str], first: int | None,
                keep_run: bool = False) -> None:
    (bq, jq, _), (bf, jf, _) = write.read(paper), write.read(new)
    tables = [("batches", bq, bf, RESULT), ("jobs", jq, jf, JOB)]
    if (paper / write.EXTRA).is_file() or "extra" in stored:
        tables.append(("extra", write.read_extra(paper), write.read_extra(new), RESULT))
    for name, q, f, key in tables:
        key = [k for k in key if k != "run" or keep_run]
        q, f = (t.loc[t.batch < first] if first else t for t in (q, f))
        if name == "extra":
            f = f.loc[f.policy.isin(q.policy.unique())]
        q, f = (t.drop(columns=[c for c in ("run", "source") if c not in key], errors="ignore").sort_values(key).reset_index(drop=True) for t in (q, f))
        rows = len(q) == len(f) and all((q[k].to_numpy() == f[k].to_numpy()).all() for k in key)
        check(f"{name}: the same rows", 0 if rows else len(q), len(q), f"{len(q)} and {len(f)}")
        columns, where = [c for c in q if c not in key and c not in MEASURED | skip], stored.get(name, {})
        wrong = missing(q, columns, where)
        check(f"{name}: stored columns as declared", len(wrong), len(columns), wrong)
        for c in [c for c in columns if rows and where.get(c) != set()]:
            has = q[c].notna().to_numpy()
            differ = np.flatnonzero(has & [not a == b for a, b in zip(q[c].astype(object).where(has), f[c].astype(object).where(f[c].notna()))])
            check(f"{name}: {c}", len(differ), int(has.sum()), f"row {differ[0]}: {q[c][differ[0]]!r} and {f[c][differ[0]]!r}" if len(differ) else "")


def same_calls(check: Checks, q: pd.DataFrame, f: pd.DataFrame, policies: set[str], executed: set[str]) -> None:
    """Every stored plan: each job's calls by device, configuration and count, a repeated call as often as it is repeated; the order in the
    tables does not matter. For the `executed` policies also the counts at launch and read; where the source cut the stored `read` at the end
    of the job's profile (`profile_end`), the new one is cut there too."""
    check("calls: the policies whose plans are stored", len(policies ^ set(q.policy)), len(policies), sorted(policies ^ set(q.policy))[:2])
    key = [*(k for k in JOB if k != "run"), "instance", *CALL]
    q, f = (t.sort_values([*key, "launched", "read"], kind="stable").reset_index(drop=True) for t in (q, f.loc[f.policy.isin(policies)]))
    a, b = (Counter(t[key].itertuples(index=False, name=None)) for t in (q, f))
    differ = [*(a - b).items(), *(b - a).items()]
    check("calls: job, device, configuration, count", max((a - b).total(), (b - a).total()), len(q), differ[:1])
    if differ:
        return   # the rows do not pair up
    counts = {what: t[["launched", "read", "profile_end"]].astype("float64") for what, t in (("stored", q), ("new", f))}
    wanted = {"stored": q.policy.isin(executed), "new": pd.Series(True, f.index)}
    for what, t in counts.items():
        wrong = (t.launched.notna() != wanted[what]) | (t.read.notna() != wanted[what])
        check(f"calls: counts at launch and read there, {what}", int(wrong.sum()), len(t), sorted(q.policy[wrong].unique())[:2])
    has = wanted["stored"]
    old, new = (t.loc[has] for t in counts.values())
    if len(old):
        check("calls: count at launch", int((~(old.launched == new.launched)).sum()), len(old))
        read = new["read"].where(old.profile_end.isna(), np.minimum(new["read"], old.profile_end)).where(new["read"].notna())
        check("calls: count read", int((~(old["read"] == read)).sum()), len(old))


def positive(text: str) -> int:
    if int(text) < 1:
        raise argparse.ArgumentTypeError("at least 1")
    return int(text)


def objectives(check: Checks, paper: Path, new: Path) -> None:
    original = paths.STUDIES / "objectives/validation"
    old = (original / "summary.txt").read_text().rstrip("\n").split("\n")[2:-2]   # without the study's own checks and its running time
    check.lines("stored report: summary.txt, lines", (paper / "report/summary.txt").read_text().rstrip("\n").split("\n"), old)
    old_losses = read_exact(original / "batches.csv").rename(columns={"factor": "workload", "budget_ms": "deadline_ms"}).melt(["workload", "layout", "deadline_ms", "batch"], var_name="policy", value_name="old")
    m = write.read(paper / "validation")[0].merge(old_losses, on=["workload", "layout", "deadline_ms", "batch", "policy"], how="outer")
    check("stored batches.csv: batch losses", int((m.loss != m.old).sum()), len(old_losses))
    printed = {("average", "one"): ("0.170", "0.362"), ("average", "several"): ("0.136", "0.327"), ("mean", "one"): ("0.170", "0.366"), ("mean", "several"): ("0.124", "0.317"),
               ("mean, no tie step", "several"): ("0.142", "0.392"), ("largest", "one"): ("0.168", "0.366"), ("largest", "several"): ("0.120", "0.305")}   # tab:objectives
    for name, folder in (("paper", paper), ("new", new)):
        t = read_exact(folder / "report/table.csv").set_index(["objective", "calls"])
        ours = {k: tuple(f"{x:.3f}" for x in t.loc[k]) for k in t.index}
        check(f"the paper's table, digits ({name})", sum(ours.get(k) != v for k, v in printed.items()), len(printed), ours)
    check.lines("conclusion.txt, stored and new, lines", *((f / "report/conclusion.txt").read_text().split("\n") for f in (paper, new)))


def main_comparison(check: Checks, paper: Path, new: Path) -> None:
    for split in SPLITS["main"]:
        archived = (paths.EVIDENCE / "main_table" / split / ("summary.txt" if split == "validation" else "chain.log")).read_text().splitlines()
        ours = (paper / f"report/comparison_{split}.txt").read_text().splitlines()
        start = max(i for i, x in enumerate(archived) if x == "mean reported loss, %")
        check.lines(f"stored report: comparison_{split}.txt, lines", ours, archived[start:start + len(ours)])
    chosen = json.loads((paths.SELECTION / "selection.json").read_text())
    check("the paper's chosen pair", int((paper / "report/chosen.txt").read_text().strip() != METHOD_OF[run_policy(chosen["chosen"], chosen["chosen_policy"]).id]), 1)
    for ours, theirs, keys in (("selection.csv", "ranks.csv", []), ("selection_cells.csv", "cells.csv", ["layout", "deadline_ms"])):
        a, b = read_exact(paper / "report" / ours), read_exact(paths.SELECTION / theirs).rename(columns={"budget_ms": "deadline_ms"})
        b["policy"] = [run_policy(m, p).id for m, p in zip(b.model, b.policy)]
        a, b = (t.sort_values([*keys, "policy"])[a.columns].reset_index(drop=True) for t in (a, b))
        check(f"stored report: {ours}, rows", int((a != b).any(axis=1).sum()) if len(a) == len(b) else len(b), len(b))
    picks = read_exact(paper / "report/single_best.csv").set_index(["layout", "deadline_s"]).algorithm
    printed = "single best solver, chosen on validation: " + picks.rename(None).unstack().to_string().replace("\n", " | ")
    check.lines("stored report: the single best solvers as printed", [" ".join(printed.split())], [" ".join(paths.SIM_NUMBERS.read_text().splitlines()[1].split())])
    same_reports(check, paper, new)
    same_recipes(check, new.parent / "models", "static_portfolio", paths.BASELINES)


def double_load(check: Checks, paper: Path, new: Path) -> None:
    for split in SPLITS["double_load"]:
        archived = (paths.DOUBLE_LOAD / split / "summary.txt").read_text().rstrip("\n").split("\n")
        start = next(i for i, x in enumerate(archived) if x.startswith("check: ")) + 2   # after the recipes and the study's own check; the last line is its time
        check.lines(f"stored report: summary_{split}.txt, lines", (paper / f"report/summary_{split}.txt").read_text().rstrip("\n").split("\n"), archived[start:-1])
    printed = ["0.783 3.387 0.341 0.793 0.315 0.886", "0.370 1.212 0.251 0.514 0.202 0.450", "0.254 0.619 0.188 0.378 0.145 0.357", "0.208 0.517 0.162 0.319 0.122 0.263",
               "0.163 0.398 0.134 0.253 0.091 0.205"]   # tab:load
    t = read_exact(paper / "report/load.csv").set_index("deadline_ms")
    check.lines("the paper's table, digits, deadlines", [" ".join(f"{x:.3f}" for x in row) for row in t.to_numpy()], printed)
    same_reports(check, paper, new)
    same_recipes(check, new.parent / "models", "static_portfolio_double", paths.DOUBLE_LOAD)


def oracle(check: Checks, paper: Path, new: Path) -> None:
    for x in (paper, new):
        r = write.read(x / "test")[0].merge(write.read_extra(x / "test"), on=RESULT)
        check(f"the solver's loss is the simulated plan's ({x.parent.name})", int((r.loss != r.solver_loss).sum()), len(r))
        check(f"solved within the time limit ({x.parent.name})", int((r.stopped != 0).sum()), len(r))
    archived = re.sub(r", \d+ s;", ";", (paths.ORACLE / "test/summary.txt").read_text(), count=1)
    archived = re.sub(r" seconds per batch median [\d.]+, max [\d.]+;", "", archived, count=1)   # without the running times
    check.lines("stored report: summary.txt, lines", (paper / "report/summary.txt").read_text().rstrip("\n").split("\n"), archived.rstrip("\n").split("\n"))
    same_reports(check, paper, new)


def live(check: Checks, paper: Path, new: Path) -> None:
    printed = """0.292 0.282 52.2 7.79|0.158 0.163 38.9 3.56|0.118 0.121 24.4 1.41|0.100 0.103 19.4 1.61|0.082 0.087 15.0 0.24
2.525 1.808 62.8 7.47|0.182 0.185 53.9 2.64|0.137 0.135 25.6 0.39|0.122 0.116 25.0 0.46|0.097 0.102 16.7 0.19""".replace("\n", "|").split("|")   # tab:q4
    t = read_exact(paper / "report/live.csv")
    ours = [f"{a:.3f} {b:.3f} {c:.1f} {d:.2f}" for a, b, c, d in zip(t.loss_live, t.loss_sim, t.late_percent, t.longest_delay_percent)]
    check.lines("the paper's live table, digits, deadlines", ours, printed)
    same_reports(check, paper, new)


def same_reports(check: Checks, paper: Path, new: Path) -> None:
    for f in sorted((paper / "report").iterdir()):
        if f.name != "manifest.json" and not f.name.startswith("."):
            check.lines(f"{f.name}, stored and new, lines", *((x / "report" / f.name).read_text().split("\n") for x in (paper, new)))


def same_recipes(check: Checks, models: Path, folder: str, stored: Path) -> None:
    """Where the models are trained again, the static portfolio is chosen again too."""
    if models.is_dir():
        for ours, theirs in (("means.csv", "train_means.csv"), ("recipes.csv", "choice.csv")):
            a, b = read_exact(models / folder / ours), read_exact(stored / "validation" / theirs)
            check(f"static portfolio, {ours}, rows", int((a != b).any(axis=1).sum()) if a.shape == b.shape else len(b), len(b))


def main(argv: list[str] | None = None) -> bool:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("experiment", choices=list(SPLITS))
    a.add_argument("paper", type=Path)
    a.add_argument("new", type=Path)
    a.add_argument("--trial", type=positive, metavar="K", help="only the first K batches of a cell of the splits that are there, and no report (`run --limit K`)")
    args = a.parse_args(argv)
    check, paper, new = Checks(), args.paper.resolve() / args.experiment, args.new.resolve() / args.experiment
    splits = [s for s in SPLITS[args.experiment] if not args.trial or (new / s / write.FILES["batch"]).is_file()]
    if args.trial:
        check("splits of the trial", int(not splits), len(SPLITS[args.experiment]), f"no results in {new}")
    for split in splits:
        print(split)
        same_tables(check, paper / split, new / split, STORED[args.experiment], NOT_NEW.get(args.experiment, set()), args.trial,
                    args.experiment == "live")   # its runs are the days, with and without devices
        if args.experiment in PLANS:
            q, f = (write.read_calls(x / split) for x in (paper, new))
            same_calls(check, *(t.loc[t.batch < args.trial] if args.trial else t for t in (q, f)), *PLANS[args.experiment])
    if not args.trial:
        for folder in (paper, new):
            lines, wrong = trace(folder / "report")
            check(f"records: {folder.parent.name}", wrong, len(lines), [x for x in lines if "CHANGED" in x][:1])
        {"objectives": objectives, "main": main_comparison, "double_load": double_load, "oracle": oracle, "live": live}[args.experiment](check, paper, new)
    print(f"GATE EXPERIMENT {args.experiment.upper()} {'FAIL' if check.failed else 'PASS'}{' (trial)' if args.trial else ''}")
    return not check.failed


if __name__ == "__main__":
    sys.exit(not main())
