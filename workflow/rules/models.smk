# Models: the timing models refitted from the measurement runs of datasets/timing_*.json, into a new
# folder per date. Never in the default target; never writes into data/processed/models/timing/ (the stored models).
#   snakemake timing_models_gate_2026-12-21 ...  or the file targets below
import glob

TIMING_FIT_THREADS = 4   # fixed: recorded in every manifest; the run's fits are reproduced with it
TIMING_FIT_CODE = sorted(p for d in ("prediction", "fitting") for p in glob.glob(f"src/qubo_portfolio/{d}/timing/**/*.py", recursive=True)) + ["src/qubo_portfolio/paths.py", "src/qubo_portfolio/data/tables.py", "src/qubo_portfolio/features/columns.py"]
STORED_FEATURES, FULL_FEATURES = "data/processed/features", "results/paper_full/features"


# What the models read of an instance, from its settings and seed: for paper_full. The stored instances and features are never written.
rule instances_full:   # the 2,129 generated instances, half a minute
    input: "src/qubo_portfolio/data/instances.py", "src/qubo_portfolio/paths.py", sorted(glob.glob("src/qubo_portfolio/instances/*.py"))
    output: directory("results/paper_full/instances")
    threads: 8
    log: "workflow/logs/instances_full.log"
    shell: "{PY} -m qubo_portfolio.instances.generate {output} --workers {threads} > {log} 2>&1"


rule mqlib_graphs:   # the 2,264 Max-Cut graphs the features are computed from, 0.4 GB; those already there are checked and kept
    input: "scripts/download_mqlib.py", "data/INDEX.csv", DATASETS
    output: "workflow/logs/mqlib_graphs.txt"
    log: "workflow/logs/mqlib_graphs.log"
    shell: "{PY} {input[0]} --training > {log} 2>&1 && cp {log} {output}"


rule features_full:   # of every instance a model is trained or checked on, about a minute
    input: "workflow/logs/mqlib_graphs.txt", "data/INDEX.csv", DATASETS, TIMING_FIT_CODE, "src/qubo_portfolio/data/instances.py", sorted(glob.glob("src/qubo_portfolio/features/*.py")),
           instances="results/paper_full/instances"
    output: directory(FULL_FEATURES)
    threads: 8
    log: "workflow/logs/features_full.log"
    shell: "OMP_NUM_THREADS=1 {PY} -m qubo_portfolio.features.tables {output} --instances {input.instances} --workers {threads} > {log} 2>&1"


rule gate_instances:   # the generated instances against the stored ones
    input: "tests/gates/gate_instances.py", "results/paper_full/instances"
    output: "workflow/logs/gate_instances.txt"
    log: "workflow/logs/gate_instances.log"
    shell: "{PY} {input} > {log} 2>&1 && cp {log} {output}"


use rule gate_instances as gate_features with:   # the computed features against the stored ones
    input: "tests/gates/gate_features.py", FULL_FEATURES
    output: "workflow/logs/gate_features.txt"
    log: "workflow/logs/gate_features.log"


TIMING_FIT_INPUT = dict(
    descriptions=expand("datasets/timing_{m}.json", m=["m1", "m2", "fpga"]),
    runs="data/raw/timings",
    splits=["data/processed/splits/mqlib", "data/processed/splits/generated"],
    stored=["data/raw/graph_metrics/mqlib.csv", "data/raw/timings/fpga/streamed_work_2026-10-24.csv"],
    given_bases=expand("data/processed/models/timing/sa/{d}/base.json", d=["m1_cpu", "m2_cpu"]),
    code=TIMING_FIT_CODE)


rule timing_models:   # the 22 timing models (RUN_FITS), their margins, manifests and out-of-fold predictions
    input: **TIMING_FIT_INPUT, features=STORED_FEATURES
    output: directory("data/results/refit/timing_{date}")
    wildcard_constraints: date=r"\d{4}-\d{2}-\d{2}"
    threads: TIMING_FIT_THREADS
    log: "workflow/logs/timing_models_{date}.log"
    shell: "{PY} -m qubo_portfolio.fitting.timing.fit --out {output} --features {input.features} --threads " + str(TIMING_FIT_THREADS) + " > {log} 2>&1"


use rule timing_models as timing_models_full with:   # for paper_full
    input: **TIMING_FIT_INPUT, features=FULL_FEATURES
    output: directory("results/paper_full/models/timing")
    log: "workflow/logs/timing_models_full.log"


rule timing_models_gate:   # the refit against the stored models and the run's files (tests/gates/gate_timing_fit.py)
    input: refit="data/results/refit/timing_{date}", features=STORED_FEATURES, gate="tests/gates/gate_timing_fit.py", code=TIMING_FIT_CODE
    output: "workflow/logs/timing_models_gate_{date}.txt"
    wildcard_constraints: date=r"\d{4}-\d{2}-\d{2}"
    log: "workflow/logs/timing_models_gate_{date}.log"
    shell: "{PY} {input.gate} --refit {input.refit} --features {input.features} > {log} 2>&1 && cp {log} {output}"


use rule timing_models_gate as timing_models_gate_full with:   # the call-time models of paper_full
    input: refit="results/paper_full/models/timing", features=FULL_FEATURES, gate="tests/gates/gate_timing_fit.py", code=TIMING_FIT_CODE
    output: "workflow/logs/gate_timing_fit_full.txt"
    log: "workflow/logs/gate_timing_fit_full.log"


# The forest and the kNN: the hyperparameters chosen by cross-validation on the training instances, then both
# trained on all of them. Into results/paper_full/, never into data/processed/models/performance/ (the stored models).
PERFORMANCE_FIT_CODE = [*sorted(glob.glob("src/qubo_portfolio/fitting/performance/*.py")), "src/qubo_portfolio/fitting/call_times.py",
                        *sorted(glob.glob("src/qubo_portfolio/prediction/performance/*.py")), "src/qubo_portfolio/features/columns.py", "src/qubo_portfolio/data/tables.py",
                        "src/qubo_portfolio/data/profiles.py", "src/qubo_portfolio/gap.py", "src/qubo_portfolio/paths.py"]


rule performance_tuning:
    input: "data/INDEX.csv", DATASETS, TIMING_FIT_CODE, PERFORMANCE_FIT_CODE, timing="results/paper_full/models/timing", features=FULL_FEATURES
    output: directory("results/paper_full/models/tuning")
    threads: 8
    log: "workflow/logs/performance_tuning.log"
    shell: "OPENBLAS_NUM_THREADS=1 {PY} -m qubo_portfolio.fitting.performance.tuning {output} --timing-models {input.timing} --features {input.features} --threads {threads} > {log} 2>&1"


rule performance_models:
    input: "data/INDEX.csv", DATASETS, PERFORMANCE_FIT_CODE, tuned="results/paper_full/models/tuning", features=FULL_FEATURES
    output: directory("results/paper_full/models/performance")
    threads: 8
    log: "workflow/logs/performance_models.log"
    shell: "{PY} -m qubo_portfolio.fitting.performance.fit {output} --settings {input.tuned}/settings.json --features {input.features} --threads {threads} > {log} 2>&1"


rule static_portfolio:   # one recipe per layout and deadline, chosen on the training batches with the trained call-time models
    input: "data/INDEX.csv", DATASETS, TIMING_FIT_CODE, "src/qubo_portfolio/fitting/static_portfolio.py", *sorted(glob.glob("src/qubo_portfolio/scheduling/**/*.py", recursive=True)),
           *sorted(glob.glob("src/qubo_portfolio/execution/*.py")), timing="results/paper_full/models/timing", features=FULL_FEATURES
    output: directory("results/paper_full/models/static_portfolio")
    threads: 4
    params: jobs_per_device=1
    log: "workflow/logs/static_portfolio.log"
    shell: "OMP_NUM_THREADS=1 {PY} -m qubo_portfolio.fitting.static_portfolio {output} --timing-models {input.timing} --features {input.features} --jobs-per-device {params.jobs_per_device} --workers {threads} > {log} 2>&1"


use rule static_portfolio as static_portfolio_double with:   # for twice as many jobs as devices
    output: directory("results/paper_full/models/static_portfolio_double")
    params: jobs_per_device=2
    log: "workflow/logs/static_portfolio_double.log"


rule gate_performance_fit:   # the trained models and every trial of the tuning against the stored ones
    input: gate="tests/gates/gate_performance_fit.py", models="results/paper_full/models/performance", tuned="results/paper_full/models/tuning", features=FULL_FEATURES
    output: "workflow/logs/gate_performance_fit.txt"
    log: "workflow/logs/gate_performance_fit.log"
    shell: "{PY} {input.gate} {input.models} {input.tuned} {input.features} > {log} 2>&1 && cp {log} {output}"
