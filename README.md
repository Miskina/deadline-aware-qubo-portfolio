# qubo-portfolio

Code for *Deadline-Constrained Scheduling of Algorithm Portfolios under Performance Uncertainty* (M. Kovač, K. Poje, L. Hobor, M. Brčić; under review).
A batch of QUBO problems arrives with a common deadline. The method decides which algorithm runs on which device, for how many iterations and how many times.

## Reproduce the results

You need Python 3.12, [uv](https://docs.astral.sh/uv/), CMake and a C++20 compiler. No GPU or FPGA: measured times and performance are part of the data.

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

**3. Run the experiment and compare it with the paper** (10-20 minutes)

```
.venv/bin/snakemake -s workflow/Snakefile --cores 4 paper_check
```

This plans and simulates every batch again with the stored models, and stops with an error if any plan or result differs from the paper's.

**4. Check everything else against the paper** (1-2 hours)

```
GATE_WORKERS=4 .venv/bin/snakemake -s workflow/Snakefile --cores 1 gates
```

## Where the results are

| Look at | For |
|---|---|
| `results/paper_quick/objectives/report/conclusion.txt` | does the conclusion hold: a table per deadline, then the numbers |
| `results/paper_quick/objectives/report/table.csv` | the paper's table on planning objectives and the number of calls |
| `results/paper_quick/objectives/report/summary.txt` | all variants, deadlines and layouts |
| `results/paper_quick/objectives/validation/` | the loss of every batch and every job |
| `results/stored/objectives/` | the same files from the paper's own results |
| `workflow/logs/check_objectives.txt` | the comparison of the two |
| `workflow/logs/gate_main_table.txt`, `gate_live.txt`, `gate_paper_tables.txt`, ... | step 4: one file per part, ending in PASS |
| `workflow/logs/gate_conclusions.txt` | step 4: all of the paper's conclusions, tested |

So far one experiment runs from start to end this way, the study of planning objectives and several calls. The others (main comparison, twice as many jobs, best
possible plan, live runs) are checked in step 4 and will get the same form.

## Good to know

- **Exact equality** holds on the machine the paper was made on. Another processor or NumPy version can change the last digits, and the check then reports them.
- **Data:** [10.5281/zenodo.25482285](https://doi.org/10.5281/zenodo.25482285), version 1, public once the paper is. Its README explains the files. Without `--parts`, step 2 gets everything.
- **MQLib's Max-Cut graphs** are not in the data and not needed. `scripts/download_mqlib.py` gets them (112 MB).
- **Known issue, kept as in the paper:** in one live batch (test, 0.5 s) the draws of a stopped call were counted as missing. With them, the mean live loss at 0.5 s
  is 1.813 % instead of 2.525 % (simulation: 1.808 %). See `verify/live_measurements.py`.

## What is in this repository so far

It is a clean reimplementation of the code behind the paper. *Reproduced* means equal to the paper's stored results on every batch it covers.

| part | state |
|---|---|
| data layer: index of the measured data, data set descriptions, profile reader, bounds and the reported loss | reproduced |
| prediction: call times and margins, neighbour weights (forest, kNN), predicted profiles, training mean | reproduced from the stored models; the timing models also refit exactly |
| scheduling: water-filling, the local search and its starts, launch order | reproduced |
| simulation of a schedule on stored profiles and measured call times | reproduced |
| baselines: one-call rules, pairs first, single-algorithm queues, static portfolio | reproduced |
| evaluation: main table, all 29 methods, model selection, exact reference, bootstrap statistics | reproduced |
| live runs: scored from the stored energies, and replayed in simulation | reproduced |
| batches with twice as many jobs as devices | reproduced |
| other planning objectives | reproduced (the paper's variant) |
| the paper's tables, the data of its figures, 117 numbers of its text | reproduced from the stored results |
| measurement: profile builder | written; the FPGA and saving profiles are open |
| refit of the performance models; call timing, feature extraction and live execution on the devices | open |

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

To run the unit tests, which need no data: `.venv/bin/python -m unittest discover -s tests`. The solvers on a GPU need `uv sync --extra cuda` (PyTorch, CUDA 12.8).

## Licence

- **Code:** MIT, see `LICENSE`.
- **Data** (the Zenodo record and `datasets/`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), see `LICENSE-DATA`.
- **MQLib** (Dunning, Gupta and Silberholz): the fork in `external/` keeps its own MIT licence. Its Max-Cut graphs are not part of our data and
  remain under their own terms.
