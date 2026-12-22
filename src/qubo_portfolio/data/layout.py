"""Where each kind of file lives under data/. The data set descriptions say which instances; this table says where."""
POOLS = ("mqlib", "generated")
SPLITS = ("train", "validation", "test")
ALGORITHMS = ("sa", "tabu", "bsb", "dsb", "dsb_fpga")

# One file per instance (and per algorithm where the pattern names one).
PER_INSTANCE = {
    "instance": {"mqlib": "raw/instances/mqlib/{instance}.zip", "generated": "raw/instances/generated/{instance}.npz"},
    "profile": "raw/profiles/{pool}/{algorithm}/{instance}.npy",        # rows: iteration counts from 0 on; columns: the runs
    "profile_info": "raw/profiles/{pool}/{algorithm}/{instance}.json",  # "grid": the counts of the rows
}
# One table per pool.
PER_POOL = {
    "bounds": "processed/bounds/{pool}.csv",   # L_Q and C_Q as the paper's run used them
    "qubo_features": "processed/features/qubo/{pool}.csv",
    "graph_metrics": {"mqlib": "raw/graph_metrics/mqlib.csv", "generated": "processed/features/graph_metrics/generated.csv"},
}


def path(kind: str, pool: str, instance: str | None = None, algorithm: str | None = None) -> str:
    """The path under data/ of one file."""
    pattern = PER_INSTANCE.get(kind) or PER_POOL[kind]
    if isinstance(pattern, dict):
        pattern = pattern[pool]
    return pattern.format(pool=pool, instance=instance, algorithm=algorithm)


def paths(kind: str, pool: str, instance: str | None = None) -> list[str]:
    """Every path of a kind for one instance (one per algorithm where the kind has one), or of a per-pool table."""
    pattern = PER_INSTANCE.get(kind) or PER_POOL[kind]
    if isinstance(pattern, dict):
        pattern = pattern[pool]
    if "{algorithm}" in pattern:
        return [path(kind, pool, instance, a) for a in ALGORITHMS]
    return [path(kind, pool, instance)]
