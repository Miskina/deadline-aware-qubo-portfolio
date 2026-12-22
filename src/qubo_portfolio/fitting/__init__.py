"""Everything that is set from data before a batch arrives: models and choices. Each file's first word says from which data
(training or validation, never test). Fitting may use prediction, scheduling, execution and the losses of evaluation; prediction,
scheduling and execution never import it.

    timing/               the timing models and their margins     training set
    static_portfolio.py   the static portfolio's recipe           training batches
    single_best.py        the single best solver                  validation
    selection.py          the predictor and the planner           validation
"""
