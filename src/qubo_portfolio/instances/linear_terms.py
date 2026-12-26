"""The linear terms h, scaled by the coupling mass r_i = sum_j |w_ij|: none; independent, h_i = strength * median(r) * N(0, 1); or
structured, h_i = strength * r_i * (2 u_i - 1) with u_i the node's position."""
import numpy as np

STRENGTHS = (0.1, 0.5, 1.0, 2.0)
MODES = ("none", *(f"iid{s:g}" for s in STRENGTHS), *(f"structured{s:g}" for s in STRENGTHS))


def linear_terms(mode: str, n: int, i: np.ndarray, j: np.ndarray, w: np.ndarray, u: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """`w`: the coefficient of x_i x_j per pair."""
    if mode == "none":
        return np.zeros(n)
    mass = np.bincount(i, weights=np.abs(w), minlength=n) + np.bincount(j, weights=np.abs(w), minlength=n)
    if mode.startswith("iid"):
        return float(mode.removeprefix("iid")) * float(np.median(mass)) * rng.standard_normal(n)
    if mode.startswith("structured"):
        return float(mode.removeprefix("structured")) * mass * (2 * u - 1)
    raise ValueError(f"unknown linear terms {mode!r}")
