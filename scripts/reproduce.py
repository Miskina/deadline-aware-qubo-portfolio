"""Reproduce the paper's results and compare them with the paper.

    .venv/bin/python scripts/reproduce.py                   what can be reproduced, and how long it takes
    .venv/bin/python scripts/reproduce.py conclusions       one of them, by name (or several)
    .venv/bin/python scripts/reproduce.py from-stored       do the paper's tables, figures, numbers and conclusions follow from its stored results?
    .venv/bin/python scripts/reproduce.py recomputed        does planning and simulating every batch again give those stored results?
    .venv/bin/python scripts/reproduce.py training          does training the predictors again give the stored ones?
    .venv/bin/python scripts/reproduce.py everything        all of it

Each prints its result and whether it is the same as the paper's. A result that is there already and up to date is shown again, not
recomputed; --force runs its checks again (batches already solved with the same code and inputs are reused). --cores N sets how much of the machine is used (default 4).
"""

import argparse
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

from qubo_portfolio import paths

LOGS = "workflow/logs"  # the checks' outputs, named as in workflow/rules/gates.smk
OBJECTIVES = (paths.OUTPUTS / "paper_quick/objectives").relative_to(paths.REPO)

AGAIN = "planned and simulated again with the stored models"
STORED = "computed from the paper's stored results"
DEVICES = "computed from the energies and times recorded during the live runs"


@dataclass(frozen=True)
class Item:
    """`checks`: the names of its checks (workflow/rules/gates.smk; their output is workflow/logs/<check>.txt). `show`: files to
    print instead of the checks' output. `redo`: what --force starts from, where that is not the checks themselves.
    """

    what: str
    how: str
    minutes: int
    checks: tuple[str, ...]
    show: tuple[str, ...] = ()
    more: str = ""
    redo: tuple[str, ...] = ()


ITEMS = {
    "conclusions": Item(
        "the paper's conclusions, each tested", STORED, 3, ("gate_conclusions",)
    ),
    "main-table": Item(
        "the main comparison: mean loss of six methods per deadline",
        STORED,
        3,
        ("gate_main_table",),
    ),
    "tables": Item(
        "the paper's result tables, line by line", STORED, 2, ("gate_paper_tables",)
    ),
    "figures": Item(
        "the data of Figures 1, 2, 10 and 11",
        STORED,
        1,
        ("gate_paper_figures", "gate_reference"),
    ),
    "numbers": Item(
        "117 numbers printed in the text", STORED, 2, ("gate_paper_numbers",)
    ),
    "selection": Item(
        "the choice of predictor and planner on validation",
        STORED,
        1,
        ("gate_selection",),
    ),
    "live-table": Item(
        "the paper's table of live against simulated losses; starts no live run",
        DEVICES,
        1,
        ("gate_live",),
    ),
    "several-calls": Item(
        "one call or several per job, and what the planner minimises",
        AGAIN,
        15,
        ("check_objectives",),
        (f"{OBJECTIVES}/report/conclusion.txt",),
        f"tables: {OBJECTIVES}/report/, every batch and job: {OBJECTIVES}/validation/",
        ("objectives_run",),
    ),
    "larger-batches": Item(
        "twice as many jobs as devices", AGAIN, 15, ("gate_double_load",)
    ),
    "best-possible": Item(
        "the best plan possible with perfect knowledge",
        "computed again",
        10,
        ("gate_oracle",),
    ),
    "planners": Item(
        "every planner on every batch: water-filling, local search, the baselines",
        AGAIN,
        90,
        (
            "gate_b",
            "gate_c",
            "gate_starts",
            "gate_training_mean",
            "gate_one_call",
            "gate_pairs_first",
            "gate_static",
        ),
    ),
    "training": Item(
        "the predictors trained again: their hyperparameters searched, the forest and the kNN fitted",
        "trained on the stored profiles (the time is with --cores 8)",
        30,
        ("gate_performance_fit",),
        more="the trained models: results/paper_full/models/",
        redo=("performance_tuning",),
    ),
    "parts": Item(
        "the parts underneath: predicted times and profiles, execution, losses",
        "computed again",
        10,
        ("gate_timing", "gate_weights", "gate_a", "gate_evaluation"),
    ),
}
GROUPS = {  # name: what it answers, its items
    "from-stored": (
        "do the paper's tables, figures, numbers and conclusions follow from its stored results?",
        (
            "conclusions",
            "main-table",
            "tables",
            "figures",
            "numbers",
            "selection",
            "live-table",
        ),
    ),
    "recomputed": (
        "does planning and simulating every batch again give those stored results?",
        ("parts", "planners", "several-calls", "larger-batches", "best-possible"),
    ),
}
GROUPS["everything"] = ("both, and the training", (*(x for _, items in GROUPS.values() for x in items), "training"))


def overview() -> None:
    print("Pick an item to reproduce:\n")
    for name, item in ITEMS.items():
        print(
            f"  {name:15s} {item.what}\n  {'':15s} {item.how}; about {item.minutes} min\n"
        )
    print("Several at once:\n")
    for name, (what, items) in GROUPS.items():
        print(
            f"  {name:15s} {what}\n  {'':15s} {', '.join(items) if name != 'everything' else 'all of the above'}; about {sum(ITEMS[i].minutes for i in items)} min\n"
        )
    print("For example:  .venv/bin/python scripts/reproduce.py conclusions")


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


def run(name: str, item: Item, cores: int, force: bool) -> bool:
    """One item through the workflow; True if every result is the paper's."""
    print(
        f"\n=== {name}: {item.what}\n    {item.how}; about {item.minutes} min if not done before",
        flush=True,
    )
    t0 = time.perf_counter()
    results = [f"{LOGS}/{c}.txt" for c in item.checks]
    command = [
        str(Path(sys.executable).with_name("snakemake")),
        "--cores",
        str(cores),
        "--keep-going",
        *(["--forcerun", *(item.redo or results)] if force else []),
        "--",
        *results,
    ]
    good, said = workflow(command, len(item.checks))
    kept = [f"{LOGS}/{c}.{'txt' if good else 'log'}" for c in item.checks]
    outputs = [paths.REPO / f for f in (item.show if good and item.show else kept)]
    if not item.show:
        print(
            "\n(a / b: a of the b values or lines compared are the same as the paper's)"
        )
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
    if good and item.more:
        print(f"    {item.more}")
    return good


def get_unique_task_names_in_order(names: list[str]):
    def _expand_group_name(name: str):
        if name not in GROUPS:
            yield name
            return
        yield from GROUPS[name][1]

    seen = set()
    for task_name in names:
        for name in _expand_group_name(task_name):
            if name not in seen:
                seen.add(name)
                yield name


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "names", nargs="*", metavar="NAME", help=", ".join([*ITEMS, *GROUPS])
    )
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument(
        "--force",
        action="store_true",
        help="run the checks again; batches already solved with the same code and inputs are reused",
    )
    args = parser.parse_args()
    if not args.names:
        overview()
        return 0
    unknown_names = [n for n in args.names if n not in ITEMS and n not in GROUPS]
    if unknown_names:
        parser.error(
            f"no such result: {', '.join(unknown_names)}; there are {', '.join([*ITEMS, *GROUPS])}"
        )
    if not paths.INDEX.is_file():
        print(
            "The data is not here yet. Get it first using the download_data.py script"
        )
        return 1
    names = get_unique_task_names_in_order(args.names)
    good = {name: run(name, ITEMS[name], args.cores, args.force) for name in names}
    if len(good) > 1:
        print(
            "\nSummary\n"
            + "\n".join(
                f"  {n:15s} {'the same as the paper' if ok else 'NOT the same, or could not run'}"
                for n, ok in good.items()
            )
        )
    return 0 if all(good.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
