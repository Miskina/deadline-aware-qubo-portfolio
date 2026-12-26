"""Reproduce the paper's results and compare them with the paper.

    .venv/bin/python scripts/reproduce.py                   what can be reproduced, and how long it takes
    .venv/bin/python scripts/reproduce.py tables            one of them, by name (or several)
    .venv/bin/python scripts/reproduce.py from-stored       the paper's tables, figures, numbers and conclusions, from its stored results
    .venv/bin/python scripts/reproduce.py recomputed        every batch planned and simulated again with the stored models, then the same from these results
    .venv/bin/python scripts/reproduce.py full              the instances, their features and the models made again, then the same with these models
    .venv/bin/python scripts/reproduce.py training          only the first part of `full`

Each prints its result and whether it is the same as the paper's. A result that is there already and up to date is shown again, not
recomputed; --force runs it again (batches already solved with the same code and inputs are reused). --cores N sets how much of the machine is used (default 4).
"""

import argparse
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from tqdm import tqdm

from qubo_portfolio import paths
from qubo_portfolio.evaluation.experiment import provenance

LOGS = "workflow/logs"  # the checks' outputs, named as in workflow/rules/{paper,models}.smk
STORED, QUICK, FULL = "stored", "paper_quick", "paper_full"  # the versions of the results, results/<version>
SPLITS = ("validation", "test")
FROM = {
    STORED: "from the paper's stored results",
    QUICK: "planned and simulated again with the stored models",
    FULL: "with the models trained again",
}


@dataclass(frozen=True)
class Item:
    """`check`: its check in the workflow, per version (its output is workflow/logs/<check>.txt). `made`: its results, `show`: those of them to
    print as well, both under results/<version>. `redo`: the rule --force starts from.
    """

    what: str
    minutes: int
    check: dict[str, tuple[str, ...]]
    made: tuple[str, ...] = ()
    show: tuple[str, ...] = ()
    redo: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def version(self) -> str:
        """The version an item is made for when it is asked for by its own name."""
        return next(iter(self.check))


def experiment(
    what: str, minutes: int, name: str, splits: tuple[str, ...], own_models: bool = True
) -> Item:
    """One of the five experiments, compared batch by batch with the stored results."""
    return Item(
        what,
        minutes,
        {QUICK: (f"check_{name}",), FULL: (f"check_full_{name}",)},
        tuple(f"{name}/{x}" for x in (*splits, "report")),
        (f"{name}/report/conclusion.txt",) if name == "objectives" else (),
        {QUICK: (f"{name}_run",), FULL: (f"{name}_run" + "_full" * own_models,)},
    )


def report(what: str, part: str, show: tuple[str, ...] = ()) -> Item:
    """A part of the report, or one of its tables."""
    rule = "paper_report_files" if part in ("tables", "figures") else "paper_report_texts"
    return Item(
        what,
        2,
        {v: (f"report_{v}_{part}",) for v in (STORED, QUICK, FULL)},
        (f"paper/{part}",)
        if part in ("tables", "figures")
        else tuple(f"paper/{part}.{end}" for end in ("txt", "csv", "manifest.json")),
        show,
        {v: (rule,) for v in (STORED, QUICK, FULL)},
    )


def table(what: str, name: str) -> Item:
    return report(what, "tables", (f"paper/tables/{name}.txt",))


ITEMS = {
    "training": Item(
        "the generated instances and the features of all instances; the call-time models, the forest and the kNN trained, their hyperparameters searched",
        30,
        {FULL: ("gate_instances", "gate_features", "gate_timing_fit_full", "gate_performance_fit")},
        made=("instances", "features", "models/timing", "models/tuning", "models/performance"),
        redo={FULL: ("instances_full",)},
    ),
    "all-methods": experiment("the main comparison: all 29 methods on every batch", 90, "main", SPLITS),
    "several-calls": experiment("one call or several per job, and what the planner minimises", 25, "objectives", SPLITS[:1]),
    "larger-batches": experiment("twice as many jobs as devices", 30, "double_load", SPLITS),
    "best-possible": experiment("the best plan possible with perfect knowledge", 15, "oracle", SPLITS[1:], False),
    "live-runs": experiment("the live runs scored from the energies and times recorded on the devices; starts no live run", 1, "live", SPLITS, False),
    "tables": report("the paper's 19 result tables, line by line", "tables"),
    "figures": report("Figures 1, 2, 8, 9, 10 and 11: their data, and the drawings", "figures"),
    "numbers": report("117 numbers printed in the text", "numbers"),
    "conclusions": report("the paper's conclusions, each tested", "conclusions"),
    "main-table": table("of the tables, the main comparison", "main_rows"),
    "selection": table("of the tables, the choice of predictor and planner on validation", "selection_ranks"),
    "live-table": table("of the tables, live against simulated losses", "live"),
}
EXPERIMENTS = ("all-methods", "several-calls", "larger-batches", "best-possible", "live-runs")
REPORT = ("tables", "figures", "numbers", "conclusions")
Task = tuple[str, str]  # item, version


def tasks(names: tuple[str, ...], version: str) -> list[Task]:
    return [(name, version) for name in names]


GROUPS: dict[str, tuple[str, list[Task]]] = {  # what it does, its tasks
    "from-stored": (
        "the paper's tables, figures, numbers and conclusions, from its stored results",
        tasks(REPORT, STORED),
    ),
    "recomputed": (
        "every batch planned and simulated again with the stored models, then the same report from these results",
        tasks(EXPERIMENTS + REPORT, QUICK),
    ),
    "full": (
        "instances, features and models made again, every batch planned and simulated with these models, then the same report; and from-stored",
        [*tasks(REPORT, STORED), *tasks(("training", *EXPERIMENTS, *REPORT), FULL)],
    ),
}


def overview() -> None:
    print("Reproduce the paper:\n")
    for name, (what, parts) in GROUPS.items():
        print(
            f"  {name:15s} {what}\n  {'':15s} about {sum(ITEMS[i].minutes for i, _ in parts)} min\n"
        )
    print("Or one part of it:\n")
    for name, item in ITEMS.items():
        print(
            f"  {name:15s} {item.what}\n  {'':15s} {FROM[item.version]}; about {item.minutes} min\n"
        )
    print("For example:  .venv/bin/python scripts/reproduce.py from-stored")


def workflow(command: list[str], steps: int) -> tuple[bool, list[str]]:
    """Run Snakemake behind a progress bar with a running clock; whether it succeeded, and all it said."""
    said, over = [], threading.Event()
    with (
        tqdm(
            total=steps,
            disable=None,
            leave=False,
            bar_format="    {bar:30} step {n_fmt} of {total_fmt} done, {elapsed}",
        ) as bar,
        subprocess.Popen(
            command,
            cwd=paths.REPO,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ) as p,
    ):

        def tick() -> None:  # a step can take 20 minutes: keep the clock running
            while not over.wait(1):
                bar.refresh()

        threading.Thread(target=tick, daemon=True).start()
        assert p.stdout is not None
        for line in p.stdout:
            said.append(line.rstrip())
            if m := re.match(r"(\d+) of (\d+) steps", line):
                bar.total = int(m[2])
                bar.update(int(m[1]) - bar.n)
        over.set()
    return p.returncode == 0, said


def damaged(version: str) -> list[str]:
    """The results of a version, and the paper's own, of which a file is missing or was changed after it was made: they are made again."""
    out = []
    for v in dict.fromkeys((STORED, version)):
        for m in sorted((paths.OUTPUTS / v).glob("*/*manifest.json")) + sorted(
            (paths.OUTPUTS / v).glob("*/*/manifest.json")
        ):
            whole = m.name == "manifest.json"  # of a folder, not of <name>.txt and .csv
            made = m.parent if whole else m.with_name(m.name.replace(".manifest.json", ".txt"))
            if made.parent.name not in ("instances", "features") and provenance.changed(m):
                out.append(str(made.relative_to(paths.REPO)))
    return out


def run(name: str, version: str, cores: int, force: bool) -> bool:
    """One item through the workflow; True if every result is the paper's."""
    item, own = ITEMS[name], (paths.OUTPUTS / version).relative_to(paths.REPO)
    checks = item.check[version]
    print(
        f"\n=== {name}: {item.what}\n    {FROM[version]}; about {item.minutes} min if not done before",
        flush=True,
    )
    t0 = time.perf_counter()
    results = [f"{LOGS}/{c}.txt" for c in checks]
    again = damaged(version)
    if again:
        print("    incomplete or changed, made again where needed: " + ", ".join(again))
    if force:
        again += item.redo.get(version) or results
    command = [
        str(Path(sys.executable).with_name("snakemake")),
        "--cores",
        str(cores),
        "--keep-going",
        *(["--forcerun", *again] if again else []),
        "--",
        *results,
        *(str(own / m) for m in item.made),
    ]
    good, said = workflow(command, len(checks))
    kept = [f"{LOGS}/{c}.{'txt' if good else 'log'}" for c in checks]
    outputs = [paths.REPO / f for f in kept] + [paths.REPO / own / f for f in item.show if good]
    print("\n(a / b: a of the b values or lines compared are the same as the paper's)")
    for f in filter(Path.is_file, outputs):
        print("\n" + f.read_text().rstrip())
    if not good:
        print(
            "\nThe workflow's last messages:\n"
            + "\n".join(f"    {line}" for line in said[-15:])
        )
    print(
        f"\n--> {name}: "
        + (
            "the same as the paper"
            if good
            else "NOT the same as the paper, or it could not run: see above"
        )
        + f"  ({time.perf_counter() - t0:.0f} s)"
    )
    print("    this output is kept in " + ", ".join(kept))
    if good:
        print("    the results are in " + ", ".join(str(own / m) for m in item.made))
    return good


def get_unique_tasks_in_order(names: list[str]) -> list[Task]:
    wanted = [
        task
        for name in names
        for task in (GROUPS[name][1] if name in GROUPS else [(name, ITEMS[name].version)])
    ]
    return list(dict.fromkeys(wanted))


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "names", nargs="*", metavar="NAME", help=", ".join([*GROUPS, *ITEMS])
    )
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument(
        "--force",
        action="store_true",
        help="run it again; batches already solved with the same code and inputs are reused",
    )
    args = parser.parse_args()
    if not args.names:
        overview()
        return 0
    unknown_names = [n for n in args.names if n not in ITEMS and n not in GROUPS]
    if unknown_names:
        parser.error(
            f"no such result: {', '.join(unknown_names)}; there are {', '.join([*GROUPS, *ITEMS])}"
        )
    if not paths.INDEX.is_file():
        print(
            "The data is not here yet. Get it first using the download_data.py script"
        )
        return 1
    good = {
        (name, version): run(name, version, args.cores, args.force)
        for name, version in get_unique_tasks_in_order(args.names)
    }
    if len(good) > 1:
        print(
            "\nSummary\n"
            + "\n".join(
                f"  {n:15s} {FROM[v]:52s} {'the same as the paper' if ok else 'NOT the same, or could not run'}"
                for (n, v), ok in good.items()
            )
        )
    return 0 if all(good.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
