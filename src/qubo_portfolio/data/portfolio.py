"""The portfolio of the paper's run: its configurations (an algorithm on a device type), the device types each layout has, and
the call granularity of a device type.

The order of the configurations is the run's (the performance build's `configurations`): planners break some ties by it
(docs/PAPER_VS_CODE.md). Each configuration reads the profiles of one profile set (`sa`, `tabu`, `bsb`, `dsb`, `dsb_fpga`);
configurations of one algorithm on different devices share them (paper, Assumption "device").
"""
import json
from functools import cache
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[3] / "data"
PORTFOLIO = "processed/portfolio.json"
BUILD_CONFIG = "processed/performance_models/build/config.json"


@cache
def _read(data=DATA):
    p = json.loads((data / PORTFOLIO).read_text())
    order = json.loads((data / BUILD_CONFIG).read_text())["configurations"]
    device_of = {c: t for t, s in p["slots"].items() for c in s["configurations"]}
    return dict(configurations={c: (order[c].lower(), device_of[c]) for c in order},
                layouts={k: tuple(v) for k, v in p["layouts"].items()},
                granularity={t: int(s.get("steps_per_call", 1)) for t, s in p["slots"].items()})


def configurations():
    """The configurations in the run's order: {name: (profile set, device type)}."""
    return dict(_read()["configurations"])


def layouts():
    """{layout: its device types}."""
    return dict(_read()["layouts"])


def accepts(layout):
    """(configurations, devices) bool: device d of the layout runs configuration c."""
    types = _read()["layouts"][layout]
    return np.array([[t == d for t in types] for _, d in _read()["configurations"].values()], bool)


def granularity():
    """(configurations,) iterations per block: a call stopped at the deadline keeps its last whole block (10 on the FPGA)."""
    g = _read()["granularity"]
    return np.array([g[d] for _, d in _read()["configurations"].values()], np.int64)
