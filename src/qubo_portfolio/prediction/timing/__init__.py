"""Timing prediction (paper Sec. 4.1, "Call times"; design note 11): the predicted set-up F-hat and time per iteration s-hat of a
call, and their margins.

    model.py        CallTimeModel (protocol), TimingModel (one configuration: per target a frozen base plus a LightGBM
                    correction), `design` (the booster's inputs), `predict` (many configurations at once)
    bases/          Base (protocol); linear.LinearBase (bSB, dSB, tabu, FPGA), sa_layout.LayoutBase (SA)
    margins.py      Margins (1 + delta_F, 1 + delta_s) per configuration, beside the model
    store.py        the folder format under processed/models/timing/; load_models, load_margins
    run_inputs.py   REPRODUCTION ONLY: the run's sizes and features from outside tables

The decision time D-hat and B' are measured inputs, not a model: prediction/decision_time.py.
"""
from .bases import Base
from .bases.linear import LinearBase
from .bases.sa_layout import LayoutBase
from .margins import Margins, margins_of
from .margins import table as margin_table
from .model import RUNS, TARGETS, CallTimeModel, Target, TimingModel, design, predict
from .run_inputs import run_features, run_predict, run_sizes
from .store import load_margins, load_models

__all__ = ["Base", "CallTimeModel", "LayoutBase", "LinearBase", "Margins", "RUNS", "TARGETS", "Target", "TimingModel", "design",
           "load_margins", "load_models", "margin_table", "margins_of", "predict", "run_features", "run_predict", "run_sizes"]
