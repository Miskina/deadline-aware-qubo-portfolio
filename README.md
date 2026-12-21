# qubo-portfolio

Code for *Deadline-Constrained Scheduling of Algorithm Portfolios under Performance Uncertainty* (M. Kovač, K. Poje,
L. Hobor, M. Brčić; under review). A batch of QUBO problems arrives with a common deadline; the method decides which algorithm
runs on which device, for how many iterations and how many times, from predicted call times and predicted performance profiles.

**Status: under construction.** This repository is a clean reimplementation of the code that produced the paper's results,
built part by part. A part is accepted only when it reproduces the paper's stored results exactly.

| part | state |
|---|---|
| data layer: index of the measured data, data set descriptions, profile reader, bounds and the reported loss | done |
| scheduling and execution: water-filling, the local search, the launch rules, the value of a job | in progress |
| prediction from the stored models: call times, neighbour weights, predicted profiles | next |
| evaluation, baselines and the paper's studies | planned |
| tables and figures of the paper | planned |
| measurement: profile builder, call timing, feature extraction; live execution on the devices | planned |

The measured data (performance profiles, call-time measurements, models and results) is not in this repository. It will be
deposited with the paper; until then the gate scripts and workflow rules that read it do not run in a fresh clone.

## Layout

```
src/qubo_portfolio/
  data/          the data index, data set descriptions, readers (profiles, instances)
  gap.py         bounds, gap, the reported loss
  scheduling/    plans, batches and the planner interface; water-filling, local search, sequencing
  execution/     simulating a schedule on stored profiles and measured call times
datasets/        which instances each task uses (JSON; instances.json is the master list)
workflow/        Snakemake rules
tests/           unit tests on constructed inputs; tests/gates/ compare with the stored results (need the data)
external/        qubo-solvers (simulated annealing, tabu search) and an MQLib fork (graph metrics), as submodules
```

## Setup

Python 3.12, [uv](https://docs.astral.sh/uv/), CMake and a C++20 compiler (for the two submodules).

```
git clone --recurse-submodules https://github.com/Miskina/qubo-portfolio.git
cd qubo-portfolio
uv sync                    # add --extra cuda for the simulated-bifurcation solvers and GPU paths (PyTorch, CUDA 12.8)
.venv/bin/python -m unittest discover -s tests
```

## Licence

MIT, see `LICENSE`. The MQLib fork keeps its own MIT licence (Dunning, Gupta and Silberholz).
