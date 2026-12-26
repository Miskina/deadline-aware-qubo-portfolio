# The best possible plan

For every test batch the plan of least batch loss when the measured profiles and call times are known and deciding takes no time (paper, App. B). It bounds every method from below.

- `setup.py`: what the solver is given, and the batch in which its plan is simulated. `run.py`: solves every batch, then simulates the plan.
- `stored.py`: the paper's stored plans, simulated. `report.py`: the mean losses next to the methods', and the check that no method is below the bound.

A batch that reaches the solver's time limit (60 s) is marked, and the comparison with the paper then fails; on a busy machine run it again.
