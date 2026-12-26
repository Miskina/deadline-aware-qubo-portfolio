# Twice as many jobs as devices

The main table's six methods on batches of two jobs per device (paper, Sec. 6 "Decision overhead and batch size", App. C): three layouts, five deadlines, both splits.

- `setup.py`: the batches; the methods are the main comparison's (`../main/setup.py`). The decision times are those measured at this batch size.
- `run.py`: plans and simulates every method on every batch. `stored.py`: the paper's stored results in the same tables (values and numbers of calls; its plans are not stored).
- `report.py`: the summary, the paper's table of one and two jobs per device, and the conclusion on the static portfolio. It also reads the main comparison's test results.
