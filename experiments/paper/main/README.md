# The main comparison: 29 methods on every batch

The paper's comparison (Sec. 6, App. C), one job per device: six layouts, five deadlines, 7,920 validation and 8,045 test batches.

- `setup.py`: the batches and the 29 methods: each its planner, the prediction it plans on, and the measured decision time it is charged.
- `run.py`: plans and simulates every method on every batch of a split, and keeps every planned call. `stored.py`: the paper's stored results in the same tables.
- `report.py`: what is chosen on validation (predictor and planner, single best solver), then the comparison with intervals and the 29 mean losses, from either.

Reproduce it: `.venv/bin/snakemake -s workflow/Snakefile --cores 8 workflow/logs/check_main.txt`.

As in the paper's run, greedy, job by job and the single-algorithm queues never plan a call longer than the job's own stored profile, which is measured data: a real scheduler
would not have it.
