"""Which pairs of variables are coupled: random graphs of nine shapes, their density set by bisection, and five other families. Every
sampler returns the pairs i < j, a position in [0, 1] per node (structured signs and linear terms read it) and the parameters used."""
import json
import math
from typing import Any

import networkx as nx
import numpy as np

DENSITIES = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75)
SHAPES: dict[str, dict[str, Any]] = {   # shape -> its parameters
    "er": {}, "sbm2_assort": dict(blocks=2, within=1.0, between=0.2), "sbm2_disassort": dict(blocks=2, within=0.2, between=1.0),
    "sbm4_assort": dict(blocks=4, within=1.0, between=0.15), "sbm4_disassort": dict(blocks=4, within=0.15, between=1.0),
    "rank1": {}, "banded": dict(length=0.1), "nested": {}, "latent_logistic": dict(slope=10.0, radius=0.3)}
FAMILIES = {"ba": (1, 2, 4, 8, 16), "ws": (4, 8, 16, 32), "regular": (3, 4, 6, 8, 16, 32),   # family -> degrees, or densities:
            "rgg": (0.005, 0.01, 0.02, 0.05, 0.1, 0.2), "complete": (1.0,)}
TOLERANCE, STEPS = 1e-6, 100    # of the bisection

Graph = tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]    # i, j, positions, parameters


def smallest_n(density: float) -> int:
    """The smallest n with an expected degree density * (n - 1) of at least 3."""
    return math.ceil(3 / density) + 1


def relative_probabilities(shape: str, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(relative edge probabilities (n, n) with zero diagonal, node positions)."""
    u, p = rng.uniform(size=n), SHAPES[shape]
    if shape == "er":
        W = np.ones((n, n))
    elif shape.startswith("sbm"):
        block = np.minimum((u * p["blocks"]).astype(int), p["blocks"] - 1)
        W = np.where(block[:, None] == block[None, :], p["within"], p["between"])
    elif shape == "rank1":
        W = np.outer(u, u)
    elif shape == "banded":
        W = np.exp(-np.abs(u[:, None] - u[None, :]) / p["length"])
    elif shape == "nested":
        W = 1 - np.maximum(u[:, None], u[None, :])
    else:
        z = np.column_stack([u, rng.uniform(size=n)])
        distance = np.sqrt(((z[:, None, :] - z[None, :, :]) ** 2).sum(-1))
        W = 1 / (1 + np.exp(-p["slope"] * (p["radius"] - distance)))
    np.fill_diagonal(W, 0.0)
    return W, u


def with_density(W: np.ndarray, density: float) -> tuple[np.ndarray, float, bool]:
    """(probabilities min(1, c W), their mean over the pairs, whether the density is out of reach), c by bisection."""
    w = W[np.triu_indices(len(W), 1)]
    reach = float((w > 0).mean())
    if density >= reach:
        return np.where(W > 0, 1.0, 0.0), reach, True
    low, high = 0.0, 1.0
    while np.minimum(1.0, high * w).mean() < density:
        high *= 2
    for _ in range(STEPS):
        c = (low + high) / 2
        if np.minimum(1.0, c * w).mean() < density:
            low = c
        else:
            high = c
        if high - low < TOLERANCE * high:
            break
    return np.minimum(1.0, high * W), float(np.minimum(1.0, high * w).mean()), False


def of_shape(shape: str, n: int, density: float, rng: np.random.Generator) -> Graph:
    W, u = relative_probabilities(shape, n, rng)
    P, expected, capped = with_density(W, density)
    i, j = np.triu_indices(n, 1)
    keep = rng.uniform(size=len(i)) < P[i, j]
    return i[keep], j[keep], u, dict(shape=shape, density_target=density, density_expected=expected, capped=capped, **SHAPES[shape])


def of_family(family: str, n: int, level: float, rng: np.random.Generator) -> Graph:
    seed = int(rng.integers(2 ** 31))
    if family == "complete":
        i, j = np.triu_indices(n, 1)
        return i, j, rng.uniform(size=n), dict(density_target=1.0)
    parameters: dict[str, Any]
    if family == "ba":
        parameters = dict(m=min(int(level), n - 1))
        graph, u = nx.barabasi_albert_graph(n, parameters["m"], seed=seed), np.arange(n) / max(n - 1, 1)
    elif family == "ws":
        parameters = dict(k=min(int(level), n - 1 - (n - 1) % 2), p=float(rng.uniform(0.01, 0.3)))
        graph, u = nx.watts_strogatz_graph(n, parameters["k"], parameters["p"], seed=seed), np.arange(n) / n
    elif family == "regular":
        degree = int(level) + (n * int(level)) % 2
        parameters = dict(d=min(degree, n - 1))
        graph, u = nx.random_regular_graph(parameters["d"], n, seed=seed), rng.uniform(size=n)
    elif family == "rgg":
        parameters, places = dict(radius=math.sqrt(level / math.pi), density_target=float(level)), rng.uniform(size=(n, 2))
        graph = nx.random_geometric_graph(n, parameters["radius"], pos={i: tuple(p) for i, p in enumerate(places)}, seed=seed)
        u = places[:, 0]
    else:
        raise ValueError(f"unknown family {family!r}")
    pairs = np.unique(np.array([(min(a, b), max(a, b)) for a, b in graph.edges() if a != b], np.int64).reshape(-1, 2), axis=0)
    return pairs[:, 0], pairs[:, 1], u, parameters


def as_json(parameters: dict[str, Any]) -> str:
    return json.dumps(parameters, default=float)
