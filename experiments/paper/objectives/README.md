# Objectives study: what the local search minimises, and one call or several

Design note 24. The paper's App. C "Planning objective and number of calls" (tab:objectives) on validation: three layouts, five
deadlines, as many and twice as many jobs as devices.

- `setup.py`: the batches, the nine rows (a planner each) and the pairs compared. The names are those of the stored files.
- `run.py`: plans and simulates every row on every batch. `stored.py`: the stored results in the same tables.
- `report.py`: the paper's table, the printed summary and the conclusion on one or several calls, from either.
- `summary.py`: the batch losses, the paired intervals (the study's draws) and the printed summary.

| Row | Objective | Calls | After the search |
|---|---|---|---|
| 1 | E[max Z] (the chosen policy) | several | |
| 2 | E[max Z] | one | |
| 3 | max E[Z] | several | |
| 4, 4f | max E[Z] | several | tie step |
| 5 | max E[Z] | one | tie step |
| 6, 6f | regret on the average profile | several | tie step |
| 7 | regret on the average profile | one | tie step |

4f and 6f get the devices' time longer by the measured search time, as if the search were free.

Reproduce it: `.venv/bin/snakemake -s workflow/Snakefile --cores 4 paper_check`. The variant in which every row is charged its own measured planning time is only in
`tests/gates/gate_objectives.py`.
