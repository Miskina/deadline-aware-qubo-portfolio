"""Does an algorithm draw from the same distribution on another device (paper, App. B)? The distance of a device's 1,024 gaps to the
reference device's, against the distance of a second seed on the reference, from the stored points of the check: per
instance and iteration count w1 (Wasserstein-1 distance) and dq01 (change of the 11th lowest gap), in 1e-3 gap units."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from ..statistics.inference import holm
from .style import row, tabular

FLOOR = "floor"      # the second seed's rows
ROUNDS, SEED = 2000, 0
POINT = ["instance", "algorithm", "N"]
PRINTED = (("bsb", "bSB/CPU", "bSB", "CPU"), ("bsb", "bSB/GPU@strix", "bSB", "GPU of M2"), ("dsb", "dSB/CPU", "dSB", "CPU"),
           ("dsb", "dSB/GPU@strix", "dSB", "GPU of M2"), ("dsb", "dSB/FPGA", "dSB", "FPGA"), ("sa", "SA/CPU@strix", "SA", "CPU of M2"),
           ("tabu", "tabu/CPU@strix", "tabu", "CPU of M2"))


def compare(points: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(summary, tests) by (algorithm, run): distances averaged per instance over its counts, their ratio of sums with a 95 %
    interval over instances, and one-sided Wilcoxon tests (device above second seed) for w1 and |dq01|, Holm over all of them."""
    seed = points.loc[points.run == FLOOR].set_index(POINT)[["w1", "dq01"]].add_suffix("_floor")
    rng, summary, tests = np.random.default_rng(SEED), {}, {}
    for key, d in points.loc[points.run != FLOOR].groupby(["algorithm", "run"], sort=False):
        d = d.join(seed, on=POINT)
        d = d.assign(change=d.dq01.abs(), change_floor=d.dq01_floor.abs())
        per = d.groupby("instance")[["w1", "w1_floor", "change", "change_floor"]].mean()
        w, f = per.w1.to_numpy(), per.w1_floor.to_numpy()
        i = rng.integers(0, len(per), (ROUNDS, len(per)))
        ratios = w[i].sum(1) / np.maximum(f[i].sum(1), 1e-300)
        for name, x, y in (("w1", per.w1, per.w1_floor), ("abs_dq01", per.change, per.change_floor)):
            tests[(*cast(tuple, key), name)] = float(cast(Any, wilcoxon(x - y, alternative="greater")).pvalue) if (x != y).any() else 1.0
        summary[key] = dict(instances=len(per), points=len(d), w1_mean=float(per.w1.mean()), w1_floor_mean=float(per.w1_floor.mean()),
                            w1_ratio=float(per.w1.sum() / per.w1_floor.sum()), w1_ratio_lo=float(np.quantile(ratios, .025)),
                            w1_ratio_hi=float(np.quantile(ratios, .975)), abs_dq01_mean=float(per.change.mean()),
                            abs_dq01_floor_mean=float(per.change_floor.mean()),
                            w1_over_sd_median=float((d.w1 / d.sd_ref.where(d.sd_ref > 0)).median()), same_runs_mean=float(d.same_runs.mean()))
    p = pd.Series(tests).rename_axis(["algorithm", "run", "metric"])
    return pd.DataFrame.from_dict(summary, orient="index"), pd.DataFrame({"p": p, "p_holm": holm(p.to_list())[0]})


def table(summary: pd.DataFrame) -> str:
    """The configurations of the portfolio; where every run is equal to the reference's there is nothing to compare."""
    rows = []
    for algorithm, run, name, device in PRINTED:
        s: Mapping[str, float] = summary.loc[(algorithm, run)].to_dict()
        cells = (["same runs", "0", "--"] if s["same_runs_mean"] == 1 else
                 [f"{s['w1_ratio']:.2f} [{s['w1_ratio_lo']:.2f}, {s['w1_ratio_hi']:.2f}]", f"{s['abs_dq01_mean']:.3f}", f"{s['abs_dq01_floor_mean']:.3f}"])
        rows.append(row([name, device, *cells]))
    head = [r" & & distance relative & \multicolumn{2}{c}{change of the value ($10^{-3}$)} \\", r"\cmidrule(lr){4-5}",
            r"algorithm & device & to a second seed & device & second seed \\"]
    return tabular("llrrr", head, rows)
