"""The values of the couplings: a magnitude times a sign. The signs are random with a given share of negative ones, or structured: they
follow which half of [0, 1] the two nodes' positions lie in, a tenth of them flipped."""
import numpy as np

MAGNITUDES = ("gauss", "uniform", "rademacher", "exponential", "student_t1.5", "student_t3", "lognormal1", "lognormal2", "loguniform3",
              "int1-5")
SIGNS = ("neg0.25", "neg0.5", "neg0.75", "structured")
FLIPPED = 0.1


def magnitudes(kind: str, m: int, rng: np.random.Generator) -> np.ndarray:
    if kind == "gauss":
        return np.abs(rng.standard_normal(m))
    if kind == "uniform":
        return 1.0 - rng.uniform(size=m)
    if kind == "rademacher":
        return np.ones(m)
    if kind == "exponential":
        return rng.exponential(1.0, size=m)
    if kind.startswith("student_t"):
        return np.abs(rng.standard_t(float(kind.removeprefix("student_t")), size=m))
    if kind.startswith("lognormal"):
        return rng.lognormal(0.0, float(kind.removeprefix("lognormal")), size=m)
    if kind == "loguniform3":
        return 10.0 ** rng.uniform(-3.0, 0.0, size=m)
    if kind == "int1-5":
        return rng.integers(1, 6, size=m).astype(float)
    raise ValueError(f"unknown magnitude {kind!r}")


def signs(mode: str, i: np.ndarray, j: np.ndarray, u: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if mode.startswith("neg"):
        return np.where(rng.uniform(size=len(i)) < float(mode.removeprefix("neg")), -1.0, 1.0)
    if mode == "structured":
        half = np.where(u < 0.5, 1.0, -1.0)
        s = half[i] * half[j]
        return np.where(rng.uniform(size=len(i)) < FLIPPED, -s, s)
    raise ValueError(f"unknown sign mode {mode!r}")


def couplings(magnitude: str, sign: str, i: np.ndarray, j: np.ndarray, u: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    w = magnitudes(magnitude, len(i), rng) * signs(sign, i, j, u, rng)
    w[w == 0] = np.finfo(float).tiny     # a drawn pair stays a pair
    return w
