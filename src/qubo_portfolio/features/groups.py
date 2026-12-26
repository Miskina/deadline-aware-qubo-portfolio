"""The features computed here, one function per group: size, linear terms, coefficients and bound. Every value is finite; a feature
without meaning (no couplings, a constant) is 0. The arithmetic keeps the order of the paper's extraction: its last digits depend on it."""
import numpy as np

from .problem import Form

ZERO = 1e-12                       # a field this small against the couplings is rounding
TAIL, FEWEST_IN_TAIL = 0.05, 10    # the largest couplings of the tail index

Values = dict[str, float]


def size(p: Form) -> Values:
    m = len(p.w)
    return dict(qf_log10_n=float(np.log10(p.n)), qf_log10_pairs=float(np.log10(1 + m)), qf_density=2.0 * m / (p.n * (p.n - 1)) if p.n > 1 else 0.0)


def _share(a: float, b: float) -> float:
    return float(a / (a + b)) if a + b > 0 else 0.0


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    sa, sb = a.std(), b.std()
    return 0.0 if sa == 0 or sb == 0 else float(((a - a.mean()) * (b - b.mean())).mean() / (sa * sb))


def linear_terms(p: Form) -> Values:
    """The linear terms against the couplings, for x in {0, 1} (lin, dom) and for spins in {-1, 1} (ifield, idom, conflict)."""
    size_of = np.abs(p.w)
    mass, total = p.over_couplings(size_of), p.over_couplings(p.w)
    field = p.q / 2.0 + total / 4.0
    field[np.abs(field) <= ZERO * np.maximum(mass / 4.0, np.abs(p.q))] = 0.0
    out = dict(qf_lin_share=_share(np.abs(p.q).sum(), size_of.sum()), qf_ifield_share=_share(np.abs(field).sum(), size_of.sum() / 4.0),
               qf_dom_median=0.0, qf_dom_max=0.0, qf_dom_gt1=0.0, qf_idom_median=0.0, qf_idom_gt1=0.0, qf_corr_h_s=0.0, qf_conflict=0.0)
    coupled = mass > 0
    if coupled.any():
        dominance = np.abs(p.q[coupled]) / mass[coupled]
        of_spins = np.abs(field[coupled]) / (mass[coupled] / 4.0)
        out |= dict(qf_dom_median=float(np.median(dominance)), qf_dom_max=float(dominance.max()), qf_dom_gt1=float((dominance > 1).mean()),
                    qf_idom_median=float(np.median(of_spins)), qf_idom_gt1=float((of_spins > 1).mean()),
                    qf_corr_h_s=_correlation(p.q[coupled], total[coupled]))
    sign = np.sign(field)
    both = (sign[p.i] != 0) & (sign[p.j] != 0)
    if both.any():
        conflict = (p.w * sign[p.i] * sign[p.j] > 0) & both
        out["qf_conflict"] = float(size_of[conflict].sum() / size_of[both].sum())
    return out


def coefficients(p: Form) -> Values:
    """The distribution of the couplings: share of positive ones, log10 range, coefficient of variation, excess kurtosis, tail index."""
    m = len(p.w)
    if m == 0:
        return dict(qf_w_pos_share=0.0, qf_w_log_range=0.0, qf_w_abs_cv=0.0, qf_w_abs_logkurt=0.0, qf_w_tail_hill=0.0)
    a = np.abs(p.w)
    mean, sd = a.mean(), a.std()
    kurtosis = float(((a - mean) ** 4).mean() / sd ** 4 - 3) if sd > 0 else 0.0
    return dict(qf_w_pos_share=float((p.w > 0).mean()), qf_w_log_range=float(np.log10(a.max() / a.min())), qf_w_abs_cv=float(sd / mean),
                qf_w_abs_logkurt=float(np.sign(kurtosis) * np.log1p(abs(kurtosis))), qf_w_tail_hill=_hill(a))


def _hill(a: np.ndarray) -> float:
    """Hill's estimate of the tail index, from the largest TAIL of the values."""
    k = max(FEWEST_IN_TAIL, int(TAIL * len(a)))
    if len(a) <= k:
        return 0.0
    ordered = np.sort(a)
    start = ordered[-k - 1]
    excess = float(np.log(ordered[-k:] / start).mean()) if start > 0 else 0.0
    return 1.0 / excess if excess > 0 else 0.0


def bound(p: Form) -> Values:
    """The trivial lower bound over the sum of all coefficients' sizes, in [-1, 0]."""
    scale = float(np.abs(p.q).sum() + np.abs(p.w).sum())
    return dict(qf_ltriv_cq=float(np.minimum(p.q, 0).sum() + np.minimum(p.w, 0).sum()) / scale if scale > 0 else 0.0)
