# qubo-portfolio

Code for _Deadline-Constrained Scheduling of Algorithm Portfolios under Performance Uncertainty_ (M. Kovač, K. Poje, L. Hobor, M. Brčić; under review).
Scheduling a batch of QUBO problems on a set of hardware devices within a time budget.

## Reproduce the results

You need Python 3.12, [uv](https://docs.astral.sh/uv/), CMake and a C++20 compiler.

**1. Install**

```
git clone --recurse-submodules https://github.com/Miskina/deadline-aware-qubo-portfolio.git
cd deadline-aware-qubo-portfolio
uv sync
```

**2. Get the data** (about 4 GB to download, 10 GB unpacked, into `data/`)

```
.venv/bin/python scripts/download_data.py --parts results processed measurements profiles_mqlib profiles_generated
```

**3. Reproduce the results**

```
.venv/bin/python scripts/reproduce.py                          # what can be reproduced, and how long it takes
.venv/bin/python scripts/reproduce.py from-stored              # about 10 minutes
.venv/bin/python scripts/reproduce.py recomputed --cores 8     # about 3 hours
.venv/bin/python scripts/reproduce.py full --cores 12          # about 1.5 hours; downloads 0.4 GB of graphs
```

All three end with the paper's tables, figures, numbers and tested conclusions, and compare them with the paper. They differ in where they start:

| Command | Starts from | Results in |
|---|---|---|
| `from-stored` | the paper's stored results: every batch's loss is read, nothing is planned | `results/stored/` |
| `recomputed` | the stored models: every batch is planned and simulated again | `results/paper_quick/` |
| `full` | the seeds of the generated instances and MQLib's graphs: instances, features and models are made again, then every batch is planned and simulated with these models. Includes `from-stored` | `results/paper_full/` |

The measurements stay as they are: performance profiles, call times, decision times and the live runs were recorded on our devices, and nothing is sent to a device.

In each results folder, `paper/` holds the tables (`.tex` and readable `.txt`), the figures (`.pdf` and their data as `.csv`), `numbers.txt` and `conclusions.txt`. The folders of the five
experiments hold the loss of every batch and job. Each step ends with `the same as the paper` or `NOT the same as the paper`; what was printed is kept in `workflow/logs/`.

One part can be run by its name:

| Name | What |
|---|---|
| `tables`, `figures`, `numbers`, `conclusions` | one part of the report, from the stored results |
| `main-table`, `selection`, `live-table` | prints one table: the main comparison, the choice of predictor and planner, live against simulated losses |
| `all-methods`, `several-calls`, `larger-batches`, `best-possible`, `live-runs` | one experiment of `recomputed` |
| `training` | the first part of `full`: instances, features and models |

Behind the script is a Snakemake workflow (`workflow/`), which recomputes only what is out of date.

## Good to know

- **Exact equality** holds on the machine the paper was made on. Another processor or NumPy version can change the last digits, and the check then reports them.
- **Data:** [10.5281/zenodo.25482285](https://doi.org/10.5281/zenodo.25482285), version 1, public once the paper is. Its README explains the files. Without `--parts`, step 2 gets everything.
- **MQLib's Max-Cut graphs** are not in the data. `full` and `training` get the 2,264 they need from MQLib's public storage (0.4 GB); the other commands do not need them.
- **A few inputs of the report are results of the paper that are not made again** (for instance the study of reused draws). They are listed in `experiments/paper/report/README.md` and marked in the report.
- **Known issue, kept as in the paper:** in one live batch (test, 0.5 s) the draws of a stopped call were counted as missing. With them, the mean live loss at 0.5 s
  is 1.813 % instead of 2.525 % (simulation: 1.808 %). See `verify/live_measurements.py`.

## What is in this repository so far

It is a clean reimplementation of the code behind the paper. _Reproduced_ means equal to the paper's stored results on every batch it covers.

| part                                                                                                        | state                                                                   |
| ----------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| data layer: index of the measured data, data set descriptions, profile reader, bounds and the reported loss | reproduced                                                              |
| prediction: call times and margins, neighbour weights (forest, kNN), predicted profiles, training mean      | reproduced; the models trained again are the stored ones                |
| scheduling: water-filling, the local search and its starts, launch order                                    | reproduced                                                              |
| simulation of a schedule on stored profiles and measured call times                                         | reproduced                                                              |
| baselines: one-call rules, pairs first, single-algorithm queues, static portfolio                           | reproduced                                                              |
| evaluation: main table, all 29 methods, model selection, exact reference, bootstrap statistics              | reproduced                                                              |
| live runs: scored from the stored energies, and replayed in simulation                                      | reproduced                                                              |
| batches with twice as many jobs as devices                                                                  | reproduced                                                              |
| other planning objectives                                                                                   | reproduced (the paper's variant)                                        |
| the generated instances, and the features the models read                                                    | reproduced; MQLib's own metrics of its graphs and two counts of the FPGA's packing are read as stored |
| the paper's result tables, its figures with data, 117 numbers of its text, its conclusions                   | reproduced, from the stored and from recomputed results                 |
| measurement: profile builder                                                                                | written; the FPGA and saving profiles are open                          |
| call timing and live execution on the devices                                                               | open                                                                    |

## Layout

```
src/qubo_portfolio/
  data/          the data index, data set descriptions, readers (profiles, instances, batches)
  instances/     the generator of the paper's instances
  features/      what the models read of an instance
  gap.py         bounds, gap, the reported loss
  measure/       building performance profiles on a device
  prediction/    call times, decision time, predicted performance profiles
  scheduling/    plans, batches and the planner interface; water-filling, local search, sequencing; baselines/
  fitting/       everything set from data beforehand: timing models, static portfolio, single best solver, model selection
  execution/     simulating a schedule on stored profiles and measured call times
  evaluation/    batch and job tables, statistics, main table, exact reference, live readings; the paper's tables, figures and conclusions
datasets/        which instances each task uses (JSON; instances.json is the master list)
experiments/     the paper's experiments
workflow/        Snakemake rules
verify/          checks of the measured data
scripts/         downloading and unpacking the released data; downloading MQLib's graphs
tests/           unit tests on constructed inputs; tests/gates/ compare with the stored results (need the data)
external/        qubo-solvers (simulated annealing, tabu search) and an MQLib fork (graph metrics), as submodules
```

Unit tests, after step 2: `.venv/bin/python -m unittest discover -s tests`. The solvers on a GPU need `uv sync --extra cuda` (PyTorch, CUDA 12.8).

## Licence

- **Code:** MIT, see `LICENSE`.
- **Data** (the Zenodo record and `datasets/`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), see `LICENSE-DATA`.
- **MQLib** (Dunning, Gupta and Silberholz): the fork in `external/` keeps its own MIT licence. Its Max-Cut graphs are not part of our data and
  remain under their own terms.
