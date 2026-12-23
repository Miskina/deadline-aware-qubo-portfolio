"""What the forest learns from. Per training instance and algorithm the 1,024 gaps at 24 iteration counts, sorted and averaged in 32
groups of equal size; the squared distance of two such vectors is a squared distance of their quantile functions, so a split groups
instances whose whole distribution of draws is alike, not only its mean."""
import json
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ... import gap, paths
from ...data import layout, profiles

COUNTS, BINS = 24, 32


def counts(length: int) -> np.ndarray:
    """COUNTS iteration counts, evenly spaced in log N from 1 to length - 1 (short runs repeat some)."""
    return np.clip(np.round((length - 1.0) ** (np.arange(COUNTS) / (COUNTS - 1))), 1, length - 1).astype(int)


def binned(profile: profiles.Profile, length: int, bound: tuple[float, float]) -> np.ndarray:
    """(COUNTS, BINS): the mean gap of each group of draws, lowest group first."""
    gaps = np.sort(gap.gap(profiles.at(profile, counts(length)), *bound), axis=1)
    return gaps.reshape(COUNTS, BINS, -1).mean(2)


def of_instance(pool: str, name: str) -> np.ndarray:
    """The targets of one instance, algorithm after algorithm in layout.ALGORITHMS' order. The counts end where the first, full-length
    runs did (`L_trace`), also for a profile that was measured further."""
    out = []
    for algorithm in layout.ALGORITHMS:
        info = json.loads((paths.DATA / layout.path("profile_info", pool, name, algorithm)).read_text())
        out.append(binned(profiles.load(pool, algorithm, name), info["L_trace"], gap.bound(pool, name)).ravel())
    return np.concatenate(out)


def load(pools: Sequence[str], names: Sequence[str], workers: int = 4) -> np.ndarray:
    """(instances, algorithms x COUNTS x BINS)."""
    with ProcessPoolExecutor(workers) as ex:
        return np.stack(list(ex.map(of_instance, pools, names, chunksize=16)))
