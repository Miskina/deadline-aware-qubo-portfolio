"""Every path of the repository, named once (design note 11, "Paths"). Modules import these names; nothing else builds a path from
`__file__` or spells out a folder under data/.

The data root DATA is REPO/data unless the environment variable QUBO_PORTFOLIO_DATA names another folder (data unpacked
elsewhere). The index (INDEX, FILES) stays with the repository in either case: it is the record the data is checked against.
Per-instance and per-pool file kinds are templates in data/layout.py, resolved against a data root. Functions that read data take
a `data=` argument (default DATA) so that tests can point them at a temporary folder; `within(data, NAME)` is a named file under
such a root.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ["QUBO_PORTFOLIO_DATA"]) if os.environ.get("QUBO_PORTFOLIO_DATA") else REPO / "data"
DATASETS = REPO / "datasets"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
RESULTS = DATA / "results"
OUTPUTS = REPO / "results"   # what the experiments make here: <version>/<experiment>/<split> (design note 29); not in git

# The index of the data (in git).
INDEX = REPO / "data" / "INDEX.csv"
FILES = REPO / "data" / "FILES.csv.gz"
EXTERNAL = REPO / "data" / "EXTERNAL.csv.gz"      # released data only: MQLib's graphs, listed and not included
ORIGINAL = REPO / "data" / "ORIGINAL.csv"         # released data only: units that differ from the authors' (private details replaced), hashes before and after

# Single files and folders.
PORTFOLIO = PROCESSED / "portfolio.json"                              # configurations, device types, layouts
BUILD_CONFIG = PROCESSED / "performance_models/build/config.json"     # the run's order of the configurations
TIMING_MODELS = PROCESSED / "models/timing"                           # <algorithm>/<device>/{F.txt,s.txt,base.json,margins.json}
TIMING_MANIFESTS = PROCESSED / "models/timing_manifests"   # manifests of the stored (converted) timing models (design note 17)
SPLITS_MAXCUT = PROCESSED / "splits/mqlib"                 # {train,valid,test}.txt, duplicate_graphs.csv
SPLITS_GENERATED = PROCESSED / "splits/generated"          # {train,valid,test}.txt
REFITS = RESULTS / "refit"                                 # refitted models, one folder per fit (never the stored ones)
PERFORMANCE_MODELS = PROCESSED / "models/performance"                 # forest, kNN, standardiser, training instances
BOUNDS = PROCESSED / "bounds"                                         # L_Q and C_Q, one table per pool (layout.path("bounds", pool))
EXPECTED_ENERGY = BOUNDS / "expected_energy.csv"                       # E_rand of every instance (verify/expected_energy.py)
FEATURE_TIMES = RAW / "timings/features/hot_share_2026-11-12/medians.csv"   # each instance's feature extraction, ms (design note 19)
TABU_RUNS = RAW / "tabu_runs"                                         # tabu's long runs, <pool>/<instance>.{npy,json}
RUN = RESULTS / "run"                                                 # the paper's run (report_20261216)
SELECTION = RUN / "selection"                                         # the run's selection on validation (design note 20)
NUMBERS = RESULTS / "numbers"                                         # the exported CSVs behind the tables and figures
EXPORTED_BATCHES = NUMBERS / "batches.csv.gz"                         # every batch's reported loss
BUILD_INSTANCES = BUILD_CONFIG.parent / "tables/instances.csv"        # the performance build's instances: family labels (design note 14)
EVIDENCE = RESULTS / "evidence"                                       # the run's evidence studies, <study>/<split>
START_TEST = EVIDENCE / "start"                                       # the run's start test: empty, first pass, greedy (notes 15, 16)
BASELINES = EVIDENCE / "baselines"                                    # static portfolio and training mean (design note 15)
MODOS = EVIDENCE / "modos"                                            # adapted Módos et al., <split>/jobs.csv.gz (design note 18)
ORACLE = EVIDENCE / "exact_reference"                                 # the oracle over every N, test only (design note 21)
DOUBLE_LOAD = EVIDENCE / "larger_batches"                             # twice as many jobs as devices (design note 22)
STUDIES = RESULTS / "studies"                                         # side studies (bootstrap groupings, objectives, ...)
LIVE_READINGS = RESULTS / "live_readings"                             # <date>/<split>: live and simulated losses of the live runs

# Reproduction only: the run's outside tables, read where the stored results must be matched (PLAN.md, ground rule 7).
JUMP_COUNTS = RAW / "reproduction/profile_grids/jump_counts_2026-11-23.csv"   # the jump targets of the paper's grid rule (B1)
MQLIB_INFO = RAW / "instances/metadata/mqlib_info.csv"                       # n and m of the Max-Cut graphs (m with zero weights)
GENERATED_GENERATOR = RAW / "instances/metadata/generated_generator.csv"     # n_nodes, n_edges of the generated instances
GRAPH_METRICS_MQLIB = RAW / "graph_metrics/mqlib.csv"                        # the 72 MQLib metrics of the Max-Cut graphs
GRAPH_METRICS_GENERATED = PROCESSED / "features/graph_metrics/generated.csv"  # the same of the generated coupling graphs
HOT_SHARE = PROCESSED / "features/hot_share/hot_share.csv"                   # SA's hot_share
FPGA_STREAMED_WORK = RAW / "timings/fpga/streamed_work_2026-10-24.csv"       # the FPGA's streamed work
PAPER_RECORDS = RAW / "reproduction/paper"                                   # the paper's printed records (design note 13, §5 item 1)
SIM_NUMBERS = PAPER_RECORDS / "sim_numbers.txt"                              # the simulated numbers of the text (sim_numbers.py)
PAPER_FIGURES = PAPER_RECORDS / "figures"                                    # Figure_{08,09,11}_*.csv of the minimal data set
LIVE_DECISION = PAPER_RECORDS / "live_decision"                              # live_decision.py's {batches,decision_time,loss}.csv
PAPER_TABLES = PAPER_RECORDS / "tables"                                      # the paper's table files, <name>.tex (design note 26)
ENERGY_EXAMPLES = PAPER_RECORDS / "energy_examples.csv"                      # the energy examples at full precision
FIGURE_TRACES = RAW / "figure_traces"                                        # Figure 2's two long runs, <algorithm>/<instance>.npy
DEVICE_CHECKS = RAW / "device_checks"                                        # another device against a second seed, <date>/points.csv.gz


def within(data: Path, path: Path) -> Path:
    """The file `path` (a name of this module under DATA) under the data root `data`; `path` itself when data is DATA."""
    return Path(data) / path.relative_to(DATA)
