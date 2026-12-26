"""MQLib's instance metrics (Dunning, Gupta and Silberholz), computed by its own code, of two graphs of a problem:
    couplings           the variables as nodes, the couplings divided by their mean size as edge weights
    with_linear_terms   MQLib's own conversion of a QUBO to Max-Cut, with one more node for the linear terms: what the paper's call-time
                        models read"""
import mqlib_metrics
import numpy as np
import scipy.sparse as sp

from . import columns
from .groups import Values
from .problem import Form


def couplings(p: Form) -> Values:
    names = (*columns.GRAPH, *columns.SPECTRAL)
    if p.n < 2 or len(p.w) == 0:
        return dict.fromkeys(names, 0.0)
    J = p.w / 4.0
    metrics, _ = mqlib_metrics.graph_metrics(p.n, p.i, p.j, J / np.abs(J).mean())
    return {x: float(metrics[x.split("_", 2)[2]]) for x in names}     # qf_g1_<metric>, qf_s1_<metric>


def with_linear_terms(p: Form) -> Values:
    half = sp.coo_array((p.w / 2, (p.i, p.j)), shape=(p.n, p.n)).tocsr()
    metrics, _ = mqlib_metrics.qubo_metrics(half, p.q)     # reads the upper half of Q
    return {x: float(metrics[x]) for x in columns.WITH_LINEAR_TERMS}
