# Data of "Deadline-Constrained Scheduling of Algorithm Portfolios under Performance Uncertainty"

M. Kovač, K. Poje, L. Hobor, M. Brčić. Version 1: the measurements, models and results exactly as the paper used them.

- **Code:** https://github.com/Miskina/deadline-aware-qubo-portfolio (its README has the commands).
- **Licence:** CC BY 4.0 for the data (`LICENSE-DATA`), MIT for the code and scripts (`LICENSE`).

## Getting it
From a clone of the code: `.venv/bin/python scripts/download_data.py`. It downloads, checks and unpacks everything into `data/`. With the files already
downloaded: `.venv/bin/python scripts/unpack_release.py FOLDER`. By hand: every `.tar.zst` unpacks with `tar --zstd -xf`, all into one folder.

## Files
| File | Holds |
|---|---|
| `results.tar.zst` | the paper's run, its further studies, the live readings, the numbers behind the tables and figures |
| `processed.tar.zst` | fitted models, safety margins, features, data splits, bounds, the portfolio |
| `measurements.tar.zst` | measured call times, live runs, device checks, the traces of Figure 2, instance metadata |
| `profiles_mqlib.tar.zst`, `profiles_generated.tar.zst` | performance profiles, per pool of instances |
| `instances_generated.tar.zst` | the generated QUBO instances |
| `tabu_runs.tar.zst` | tabu search's full-length runs, of which its profiles are rows; not needed for the reproduction command |
| `ARCHIVES.csv` | the archives with their sizes and sha256 |
| `INDEX.csv`, `FILES.csv.gz` | every unit of the data, and every file with its sha256 |
| `EXTERNAL.csv.gz` | the MQLib graph files, listed only: name, size, sha256 |
| `ORIGINAL.csv` | the checksums of the units that differ from the authors' own copy (see "Changed for the release") |
| `minimal_dataset.zip` | the small data set submitted with the paper: enough for its tables and figures |

## Reading a performance profile
`raw/profiles/<pool>/<algorithm>/<instance>.npy` is a float64 matrix of **energies** (lower is better) of the QUBO in minimisation form.
- **Rows:** iteration counts, listed as `grid` in the `.json` file beside it. The first is 0: the start states, before any iteration.
- **Columns:** 1,024 runs, in the order they were run, not sorted. For SA and simulated bifurcation every row is a separate
  measurement with the schedule sized to that many iterations; tabu search has no schedule, and its rows are taken from one full-length run.
- **The value the paper uses** is the 11th lowest energy of a row (of all draws of a job's calls), as a gap: (E - L_Q) / C_Q, both in `processed/bounds/`.
- **Between two rows:** sort each row, then interpolate linearly in log(iterations). Below 1 iteration: row 0. Beyond the last: the last row.
- **Algorithms:** `sa`, `tabu`, `bsb`, `dsb`, and `dsb_fpga` for the FPGA. The simulated-bifurcation energies were computed in float32.

Call times and deadlines are in milliseconds, losses in %. In the live runs' energies, a run that did not finish is NaN or infinite.

## Not included
The MQLib Max-Cut graphs (Dunning, Gupta and Silberholz). `scripts/download_mqlib.py` in the code gets them from the library's storage and checks them against
`EXTERNAL.csv.gz`. Reproducing the paper's results does not need them.

## Changed for the release
Names of computers, cluster nodes and users, folder names of home directories, a private network address and e-mail addresses were replaced in text files, and so were the names of the original project's folders and notes (`project`, `paper`, `the lab notes`). No
measured value was changed.
