"""The settings of the paper's generated instances: every connectivity family at every level, sizes stratified in log n, and within each
of these cells the magnitudes, signs and linear terms in equal shares. One seed gives the design, and from it every instance's own."""
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from . import connectivity, couplings, linear_terms

SEED = 20261020
SMALLEST, LARGEST = 64, 1000                 # n
PER_SHAPE_AND_DENSITY = 17
PER_LEVEL = {"ba": 30, "ws": 38, "regular": 25, "rgg": 25, "complete": 150}


@dataclass(frozen=True)
class Settings:
    """One instance: a row of the settings table, under its column names."""
    instance_id: str
    set: str
    family: str
    family_kind: str        # graphon: a shape of connectivity.SHAPES at a density; nongraphon: one of connectivity.FAMILIES at a level
    level: float
    n_nodes: int
    weight_magnitude: str
    sign_mode: str
    field_mode: str
    instance_seed: int


def cells() -> list[tuple[str, float, int]]:
    """(family, level, number of instances)."""
    return [(s, d, PER_SHAPE_AND_DENSITY) for s in connectivity.SHAPES for d in connectivity.DENSITIES] + [
        (f, level, PER_LEVEL[f]) for f, levels in connectivity.FAMILIES.items() for level in levels]


def balanced(values: Sequence[str], k: int, rng: np.random.Generator) -> list[str]:
    """k of the values in random order, in equal shares up to the few that are cut off."""
    repeated = list(values) * (k // len(values) + 1)
    rng.shuffle(repeated)
    return repeated[:k]


def design() -> list[Settings]:
    rng = np.random.default_rng(SEED)
    rows: list[tuple[str, str, float, int, str, str, str]] = []
    for family, level, k in cells():
        by_density = family in connectivity.SHAPES or family == "rgg"
        low = max(SMALLEST, connectivity.smallest_n(level)) if by_density else SMALLEST
        edges = np.linspace(math.log(low), math.log(LARGEST + 1), k + 1)
        sizes = [int(math.exp(rng.uniform(edges[t], edges[t + 1]))) for t in range(k)]
        rng.shuffle(sizes)
        drawn = [balanced(v, k, rng) for v in (couplings.MAGNITUDES, couplings.SIGNS, linear_terms.MODES)]
        kind = "graphon" if family in connectivity.SHAPES else "nongraphon"
        rows += [(family, kind, float(level), min(max(n, low), LARGEST), w, s, h) for n, w, s, h in zip(sizes, *drawn)]
    seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(SEED).spawn(len(rows))]
    return [Settings(f"nqa_{t:05d}", "A", *row, seed) for t, (row, seed) in enumerate(zip(rows, seeds))]
