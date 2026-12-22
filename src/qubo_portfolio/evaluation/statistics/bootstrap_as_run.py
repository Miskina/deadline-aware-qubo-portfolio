"""The original scripts' bootstrap draw orders, to reproduce their printed intervals to the last digit: reproduction only, never
a decision (design note 14, §8). Conclusions use bootstrap.py with several seeds and more draws.

    cluster_interval      sim_numbers.cluster_interval (FAM, INST): a fresh default_rng(0) per call, 2,000 multinomial draws,
                          clusters enumerated by first appearance in the rows' order (the observations sorted by layout, batch)
    batch_interval        sim_numbers boot('batch') = bootstrap_groups.batch_interval (BSH): fresh rng(0), draw matrices shared
                          by layouts of equal batch size, made in the paper's layout order
    any_family_interval   bootstrap_groups.any_family_interval: fresh rng(0), families sorted
    layout_interval       sim_numbers' layouts_ci_rows: fresh rng(0) per (layout, deadline, comparator), 2,000 draws
    sequential_intervals  one generator consumed cell after cell (BWL): main_table_20261216.py (4,000 draws, rng(0), rows x
                          deadlines), objective_test.py (2,000), more_jobs.py (4,000, after `more_jobs_generator`)
    more_jobs_generator   more_jobs.py's rng(0) after its check drew 15 samples: per layout (cpu_gpu, cpu_gpu_strix,
                          cpu_gpu_strix_fpga) and deadline, rng.choice(batches of the layout, 12, replace=False)
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .bootstrap import (ROUNDS, any_family_draws, cluster_statistic, cluster_sums, shared_batch_draws,
                        within_layout_draws)

SEED = 0
MORE_JOBS_CHECK = 60      # more_jobs.CHECK: run batches re-simulated, CHECK // deadlines per (layout, deadline)


def cluster_draws(d: pd.Series, clusters: pd.Series, layouts: Sequence[str]) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    codes, names = pd.factorize(clusters.reindex(d.index))
    S, N = cluster_sums(d, codes, len(names), layouts)
    m = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), ROUNDS)
    return cluster_statistic(m, S, N)


def cluster_interval(d: pd.Series, clusters: pd.Series, layouts: Sequence[str]) -> tuple[float, float]:
    lo, hi = np.nanpercentile(cluster_draws(d, clusters, layouts), [2.5, 97.5])
    return float(lo), float(hi)


def batch_interval(d: pd.Series, sizes: dict[str, int], layouts: Sequence[str]) -> tuple[float, float]:
    lo, hi = np.percentile(shared_batch_draws(d, sizes, layouts, np.random.default_rng(SEED)), [2.5, 97.5])
    return float(lo), float(hi)


def any_family_interval(d: pd.Series, families: Sequence[frozenset[str]], layouts: Sequence[str]) -> tuple[float, float]:
    lo, hi = np.nanpercentile(any_family_draws(d, families, layouts, np.random.default_rng(SEED)), [2.5, 97.5])
    return float(lo), float(hi)


def layout_interval(v: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(within_layout_draws([v], np.random.default_rng(SEED)), [2.5, 97.5])
    return float(lo), float(hi)


def sequential_intervals(cells: Sequence[Sequence[np.ndarray]], rng: np.random.Generator, rounds: int) -> list[tuple[float, float]]:
    """One interval per cell (the layouts' paired differences), drawn from one generator in the cells' order (np.quantile)."""
    out = []
    for ds in cells:
        lo, hi = np.quantile(within_layout_draws(ds, rng, rounds), [.025, .975])
        out.append((float(lo), float(hi)))
    return out


def more_jobs_generator(batches_per_layout: Sequence[int], deadlines: int = 5) -> np.random.Generator:
    """rng(0) as more_jobs.py left it before its bootstraps: 15 = 3 layouts x 5 deadlines samples of the run's batches."""
    rng = np.random.default_rng(SEED)
    for n in batches_per_layout:
        for _ in range(deadlines):
            rng.choice(n, MORE_JOBS_CHECK // deadlines, replace=False)
    return rng
