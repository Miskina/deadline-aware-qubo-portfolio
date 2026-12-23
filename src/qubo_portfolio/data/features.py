"""The features of an instance, by group, and which of them a model reads. The tables processed/features/qubo/{mqlib,generated}.csv
hold every group computed for the paper; a model names its columns here, because the order counts: the forest draws its columns in
turn, so another order grows other trees.

Not read by the performance models, though the tables hold them: SAMPLED_TRIANGLES (they cost decision time and brought no measurable
gain), LANCZOS (too expensive before a deadline), and the columns `t_*` (how long the extraction took).

The call-time models still read the MQLib metrics of another graph, as the paper's run did (prediction/timing/run_inputs.py). In the
corrected version one extraction from the QUBO serves every model, and theirs becomes another selection from these groups."""
_MOMENTS = ("min", "max", "mean", "stdev", "const")
_SHAPED = ("clust", "deg", "weight", "avg_neighbor_deg", "avg_deg_conn", "core")

SIZE = ("qf_log10_n", "qf_log10_pairs", "qf_density")
GRAPH = tuple(f"qf_g1_{x}" for x in (              # MQLib's Max-Cut metrics, of the graph of couplings
    *(f"clust_{m}" for m in _MOMENTS), *(f"deg_{m}" for m in _MOMENTS), "percent_pos", *(f"weight_{m}" for m in _MOMENTS),
    "chromatic", "disconnected", "assortativity",
    *(f"{x}_{m}" for x in ("avg_neighbor_deg", "avg_deg_conn", "core") for m in _MOMENTS), "mis",
    *(f"{x}_{m}" for m in ("log_kurtosis", "log_abs_skew", "skew_positive") for x in _SHAPED)))
SPECTRAL = ("qf_s1_log_norm_ev1", "qf_s1_log_norm_ev2", "qf_s1_log_ev_ratio")
LINEAR_TERMS = ("qf_lin_share", "qf_ifield_share", "qf_dom_median", "qf_dom_max", "qf_dom_gt1", "qf_idom_median", "qf_idom_gt1",
                "qf_corr_h_s", "qf_conflict")     # against the couplings
COEFFICIENTS = ("qf_w_pos_share", "qf_w_log_range", "qf_w_abs_cv", "qf_w_abs_logkurt", "qf_w_tail_hill")
BOUND = ("qf_ltriv_cq",)                          # L_Q / C_Q
SAMPLED_TRIANGLES = ("qf_tri_closed", "qf_tri_frustrated")
LANCZOS = ("qf_s2_lam2", "qf_s2_lammax", "qf_s2_signed_min")

PERFORMANCE = (*SIZE, *GRAPH, *LINEAR_TERMS, *COEFFICIENTS, *BOUND, *SPECTRAL)     # 74 columns, in the paper's order
