"""Every path of the repository, named once. Modules import these names; nothing else builds a path from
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
OUTPUTS = REPO / "results"   # what the experiments make here: <version>/<experiment>/<split>; not in git

# The index of the data (in git).
INDEX = REPO / "data" / "INDEX.csv"
FILES = REPO / "data" / "FILES.csv.gz"
EXTERNAL = REPO / "data" / "EXTERNAL.csv.gz"      # released data only: MQLib's graphs, listed and not included
ORIGINAL = REPO / "data" / "ORIGINAL.csv"         # released data only: units that differ from the authors' (private details replaced), hashes before and after

# Single files and folders.
PORTFOLIO = PROCESSED / "portfolio.json"                              # configurations, device types, layouts
BUILD_CONFIG = PROCESSED / "performance_models/build/config.json"     # the run's order of the configurations
MODELS = PROCESSED / "models"                                           # the paper's models; trained again they are in results/<version>/models
TIMING_MODELS = MODELS / "timing"                                     # <algorithm>/<device>/{F.txt,s.txt,base.json,margins.json}
TIMING_MANIFESTS = PROCESSED / "models/timing_manifests"   # manifests of the stored (converted) timing models
SPLITS_MAXCUT = PROCESSED / "splits/mqlib"                 # {train,valid,test}.txt, duplicate_graphs.csv
SPLITS_GENERATED = PROCESSED / "splits/generated"          # {train,valid,test}.txt
REFITS = RESULTS / "refit"                                 # refitted models, one folder per fit (never the stored ones)
PERFORMANCE_MODELS = MODELS / "performance"                           # forest, kNN, standardiser, training instances
INSTANCES = RAW / "instances"                                          # generated/, mqlib/, metadata/; made again: results/<version>/instances
GENERATED_INSTANCES = INSTANCES / "generated"
MQLIB_GRAPHS = INSTANCES / "mqlib"                                     # MQLib's Max-Cut graphs (scripts/download_mqlib.py)
FEATURES = PROCESSED / "features"                                      # what is computed from the instances; made again: results/<version>/features
BOUNDS = PROCESSED / "bounds"                                         # L_Q and C_Q, one table per pool (layout.path("bounds", pool))
EXPECTED_ENERGY = BOUNDS / "expected_energy.csv"                       # E_rand of every instance (verify/expected_energy.py)
FEATURE_TIMES = RAW / "timings/features/hot_share_2026-11-12/medians.csv"   # each instance's feature extraction, ms
TABU_RUNS = RAW / "tabu_runs"                                         # tabu's long runs, <pool>/<instance>.{npy,json}
RUN = RESULTS / "run"                                                 # the paper's run (report_20261216)
SELECTION = RUN / "selection"                                         # the run's selection on validation
NUMBERS = RESULTS / "numbers"                                         # the exported CSVs behind the tables and figures
EXPORTED_BATCHES = NUMBERS / "batches.csv.gz"                         # every batch's reported loss
BUILD_INSTANCES = BUILD_CONFIG.parent / "tables/instances.csv"        # the performance build's instances: family labels
EVIDENCE = RESULTS / "evidence"                                       # the run's evidence studies, <study>/<split>
START_TEST = EVIDENCE / "start"                                       # the run's start test: empty, first pass, greedy (notes 15, 16)
BASELINES = EVIDENCE / "baselines"                                    # static portfolio and training mean
MODOS = EVIDENCE / "modos"                                            # adapted Módos et al., <split>/jobs.csv.gz
ORACLE = EVIDENCE / "exact_reference"                                 # the oracle over every N, test only
DOUBLE_LOAD = EVIDENCE / "larger_batches"                             # twice as many jobs as devices
STUDIES = RESULTS / "studies"                                         # side studies (bootstrap groupings, objectives, ...)
LIVE_READINGS = RESULTS / "live_readings"                             # <date>/<split>: live and simulated losses of the live runs

# Reproduction only: the run's outside tables, read where the stored results must be matched.
JUMP_COUNTS = RAW / "reproduction/profile_grids/jump_counts_2026-11-23.csv"   # the jump targets of the paper's grid rule (B1)
MQLIB_INFO = RAW / "instances/metadata/mqlib_info.csv"                       # n and m of the Max-Cut graphs (m with zero weights)
GENERATED_GENERATOR = INSTANCES / "metadata/generated_generator.csv"         # settings, n_nodes, n_edges of the generated instances
GRAPH_METRICS_MQLIB = RAW / "graph_metrics/mqlib.csv"                        # the 72 MQLib metrics of the Max-Cut graphs
GRAPH_METRICS_GENERATED = FEATURES / "graph_metrics/generated.csv"           # the same of the generated instances
HOT_SHARE = FEATURES / "hot_share/hot_share.csv"                             # SA's hot_share
FPGA_STREAMED_WORK = RAW / "timings/fpga/streamed_work_2026-10-24.csv"       # the FPGA's streamed work
PAPER_RECORDS = RAW / "reproduction/paper"                                   # the paper's printed records
SIM_NUMBERS = PAPER_RECORDS / "sim_numbers.txt"                              # the simulated numbers of the text (sim_numbers.py)
PAPER_FIGURES = PAPER_RECORDS / "figures"                                    # Figure_{08,09,11}_*.csv of the minimal data set
LIVE_DECISION = PAPER_RECORDS / "live_decision"                              # live_decision.py's {batches,decision_time,loss}.csv
PAPER_TABLES = PAPER_RECORDS / "tables"                                      # the paper's table files, <name>.tex
ENERGY_EXAMPLES = PAPER_RECORDS / "energy_examples.csv"                      # the energy examples at full precision
FIGURE_TRACES = RAW / "figure_traces"                                        # Figure 2's two long runs, <algorithm>/<instance>.npy
DEVICE_CHECKS = RAW / "device_checks"                                        # another device against a second seed, <date>/points.csv.gz


def within(data: Path, path: Path) -> Path:
    """The file `path` (a name of this module under DATA) under the data root `data`; `path` itself when data is DATA."""
    return Path(data) / path.relative_to(DATA)


def qubo_features(pool: str) -> Path:
    """The features the forest and the kNN read, one table per pool."""
    return FEATURES / f"qubo/{pool}.csv"


def feature_table(path: Path, features: Path | None = None, data: Path = DATA) -> Path:
    """The table `path` (a name under FEATURES) in the folder `features`; None: the stored folder of the data root `data`."""
    return (within(data, FEATURES) if features is None else Path(features)) / path.relative_to(FEATURES)
