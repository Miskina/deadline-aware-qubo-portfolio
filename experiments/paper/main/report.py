"""The comparison's tables from its results, stored or new. Everything chosen is chosen on validation, before the test results are read.

    python -m experiments.paper.main.report results/paper_quick/main/validation results/paper_quick/main/test results/paper_quick/main/report

selection_cells.csv, selection.csv, chosen.txt   the seven candidates (predictor and planner): mean batch loss and rank per layout and deadline,
                                                 their mean ranks, and the chosen one
single_best.csv                                  per layout and deadline the algorithm whose queue has the lowest mean batch loss on validation
comparison_<split>.txt                           static portfolio, adapted Modos et al., training mean, water-filling, empty start and the chosen
                                                 method: means, paired differences with intervals, medians, 90th percentiles
means.csv                                        mean, median and 90th percentile of the batch losses of all 29 methods, both splits"""
import argparse
from pathlib import Path

import pandas as pd

from experiments.paper.main import setup
from qubo_portfolio.evaluation import export, main_table
from qubo_portfolio.evaluation.experiment.provenance import Reads, write_files
from qubo_portfolio.evaluation.results import write
from qubo_portfolio.evaluation.results.validation import check_observations
from qubo_portfolio.fitting import selection
from qubo_portfolio.fitting.single_best import pick_single_best


def csv(t: pd.DataFrame) -> str:
    return t.to_csv(index=False, float_format="%.17g")


def read(folder: Path, split: str) -> tuple[pd.DataFrame, str]:
    """(batch rows, the run's name), of a folder that holds every method on every batch of the split."""
    batches, _, manifest = write.read(folder.resolve())
    check_observations(batches, setup.all_batches(split), [p.id for p in export.METHODS.values()], str(folder))
    if set(batches.split) != {split}:
        raise SystemExit(f"{folder}: not the {split} results")
    return batches, manifest.run


def single_best(batches: pd.DataFrame) -> pd.DataFrame:
    """Picked from the batch losses at the export's precision, as for the paper."""
    x = export.batches(batches)
    x = x.loc[x.method.str.startswith("queue+")]
    losses = {(str(k[0]), float(k[1]), str(k[2])[6:]): [float(f"{v:.{export.PRECISION['batches']}g}") for v in g.loss]
              for k, g in x.groupby(["layout", "deadline_s", "method"])}   # type: ignore[index]
    picks = pick_single_best(losses)
    return pd.DataFrame([(*k, picks[k]) for k in sorted(picks)], columns=pd.Index(["layout", "deadline_s", "algorithm"]))


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("validation", type=Path)
    a.add_argument("test", type=Path)
    a.add_argument("out", type=Path)
    args = a.parse_args()
    reads = Reads(setup.HERE)
    validation, run = read(args.validation, "validation")
    chosen = selection.select(validation)
    files = {"selection_cells.csv": csv(chosen.cells), "selection.csv": csv(chosen.ranks), "chosen.txt": f"{export.method(chosen.chosen)}\n",
             "single_best.csv": csv(single_best(validation))}
    if export.method(chosen.chosen) != main_table.CHOSEN:
        raise SystemExit(f"the validation batches choose {export.method(chosen.chosen)}, not the paper's {main_table.CHOSEN}: the comparison is with the paper's")
    test, _ = read(args.test, "test")
    for split, batches in (("validation", validation), ("test", test)):
        files[f"comparison_{split}.txt"] = main_table.text(main_table.losses(batches, run)) + "\n"
    files["means.csv"] = csv(export.summary(pd.concat([validation, test], ignore_index=True)))
    write_files(args.out, files, reads.record())


if __name__ == "__main__":
    main()
