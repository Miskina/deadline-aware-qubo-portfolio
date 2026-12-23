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
.venv/bin/python scripts/reproduce.py                 # what can be reproduced, and how long it takes
.venv/bin/python scripts/reproduce.py conclusions     # one of them
.venv/bin/python scripts/reproduce.py from-stored     # the first group below, about 15 minutes
.venv/bin/python scripts/reproduce.py recomputed      # the second group, 2-3 hours
.venv/bin/python scripts/reproduce.py training        --cores 8   # the predictors trained again, about 30 minutes
.venv/bin/python scripts/reproduce.py everything      # all of it
```

Each prints its result and ends with `the same as the paper` or `NOT the same as the paper`.

**`from-stored`: do the paper's tables, figures, numbers and conclusions follow from its stored results?** Nothing is planned again.

| Name | What |
|---|---|
| `conclusions` | the paper's conclusions, each tested |
| `main-table` | the main comparison of six methods |
| `tables`, `figures`, `numbers` | the result tables, the data of Figures 1, 2, 10 and 11, the numbers in the text |
| `selection` | the choice of predictor and planner on validation |
| `live-table` | the table of live against simulated losses, from the energies and times recorded during the live runs. It starts no live run: that needs our hardware |

**`recomputed`: does planning and simulating every batch again give those stored results?** The predictions come from the stored models; nothing is trained.

| Name | What |
|---|---|
| `parts` | predicted times and profiles, execution, losses |
| `planners` | water-filling, the local search and the baselines |
| `several-calls` | one call or several per job, and what the planner minimises |
| `larger-batches` | twice as many jobs as devices |
| `best-possible` | the best plan possible with perfect knowledge |

**`training`: does training the predictors again give the stored ones?** The search for their hyperparameters is repeated with every trial, then the forest and
the kNN are trained. The new models go to `results/paper_full/models/`; the items above keep using the stored ones.

What was printed is kept in `workflow/logs/`; `several-calls` also writes its tables and the loss
of every batch and job to `results/paper_quick/objectives/`. Behind the script is a Snakemake workflow (`workflow/`), which recomputes only what is out of date.

## Good to know

- **Exact equality** holds on the machine the paper was made on. Another processor or NumPy version can change the last digits, and the check then reports them.
- **Data:** [10.5281/zenodo.25482285](https://doi.org/10.5281/zenodo.25482285), version 1, public once the paper is. Its README explains the files. Without `--parts`, step 2 gets everything.
- **MQLib's Max-Cut graphs** are not in the data and not needed. `scripts/download_mqlib.py` gets them (112 MB).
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
| the paper's tables, the data of its figures, 117 numbers of its text                                        | reproduced from the stored results                                      |
| measurement: profile builder                                                                                | written; the FPGA and saving profiles are open                          |
| call timing, feature extraction and live execution on the devices                                           | open                                                                    |

## Layout

```
src/qubo_portfolio/
  data/          the data index, data set descriptions, readers (profiles, instances, batches)
  gap.py         bounds, gap, the reported loss
  measure/       building performance profiles on a device
  prediction/    call times, decision time, predicted performance profiles
  scheduling/    plans, batches and the planner interface; water-filling, local search, sequencing; baselines/
  fitting/       everything set from data beforehand: timing models, static portfolio, single best solver, model selection
  execution/     simulating a schedule on stored profiles and measured call times
  evaluation/    batch and job tables, statistics, main table, exact reference, live readings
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
