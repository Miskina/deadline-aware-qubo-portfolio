# Models: the timing models refitted from the measurement runs of datasets/timing_*.json, into a new
# folder per date. Never in the default target; never writes into data/processed/models/timing/ (the stored models).
#   snakemake timing_models_gate_2026-12-21 ...  or the file targets below
import glob

TIMING_FIT_THREADS = 4   # fixed: recorded in every manifest; the run's fits are reproduced with it
TIMING_FIT_CODE = sorted(p for d in ("prediction", "fitting") for p in glob.glob(f"src/qubo_portfolio/{d}/timing/**/*.py", recursive=True)) + ["src/qubo_portfolio/paths.py"]


rule timing_models:   # the 22 timing models (RUN_FITS), their margins, manifests and out-of-fold predictions
    input:
        descriptions=expand("datasets/timing_{m}.json", m=["m1", "m2", "fpga"]),
        runs="data/raw/timings",
        splits=["data/processed/splits/mqlib", "data/processed/splits/generated"],
        features=["data/raw/graph_metrics/mqlib.csv", "data/processed/features/graph_metrics/generated.csv",
                  "data/processed/features/hot_share/hot_share.csv", "data/raw/timings/fpga/streamed_work_2026-10-24.csv"],
        given_bases=expand("data/processed/models/timing/sa/{d}/base.json", d=["m1_cpu", "m2_cpu"]),
        code=TIMING_FIT_CODE,
    output: directory("data/results/refit/timing_{date}")
    wildcard_constraints: date=r"\d{4}-\d{2}-\d{2}"
    threads: TIMING_FIT_THREADS
    log: "workflow/logs/timing_models_{date}.log"
    shell: "{PY} -m qubo_portfolio.fitting.timing.fit --out {output} --threads " + str(TIMING_FIT_THREADS) + " > {log} 2>&1"


use rule timing_models as timing_models_full with:   # for paper_full
    output: directory("results/paper_full/models/timing")
    log: "workflow/logs/timing_models_full.log"


rule timing_models_gate:   # the refit against the stored models and the run's files (tests/gates/gate_timing_fit.py)
    input: refit="data/results/refit/timing_{date}", gate="tests/gates/gate_timing_fit.py", code=TIMING_FIT_CODE
    output: "workflow/logs/timing_models_gate_{date}.txt"
    wildcard_constraints: date=r"\d{4}-\d{2}-\d{2}"
    log: "workflow/logs/timing_models_gate_{date}.log"
    shell: "{PY} {input.gate} --refit {input.refit} > {log} 2>&1 && cp {log} {output}"


# The forest and the kNN: the hyperparameters chosen by cross-validation on the training instances, then both
# trained on all of them. Into results/paper_full/, never into data/processed/models/performance/ (the stored models).
PERFORMANCE_FIT_CODE = [*sorted(glob.glob("src/qubo_portfolio/fitting/performance/*.py")), "src/qubo_portfolio/fitting/call_times.py",
                        *sorted(glob.glob("src/qubo_portfolio/prediction/performance/*.py")), "src/qubo_portfolio/data/features.py",
                        "src/qubo_portfolio/data/profiles.py", "src/qubo_portfolio/gap.py", "src/qubo_portfolio/paths.py"]


rule performance_tuning:
    input: "data/INDEX.csv", TIMING_FIT_CODE, PERFORMANCE_FIT_CODE, timing="results/paper_full/models/timing"
    output: directory("results/paper_full/models/tuning")
    threads: 8
    log: "workflow/logs/performance_tuning.log"
    shell: "OPENBLAS_NUM_THREADS=1 {PY} -m qubo_portfolio.fitting.performance.tuning {output} --timing-models {input.timing} --threads {threads} > {log} 2>&1"


rule performance_models:
    input: "data/INDEX.csv", PERFORMANCE_FIT_CODE, tuned="results/paper_full/models/tuning"
    output: directory("results/paper_full/models/performance")
    threads: 8
    log: "workflow/logs/performance_models.log"
    shell: "{PY} -m qubo_portfolio.fitting.performance.fit {output} --settings {input.tuned}/settings.json --threads {threads} > {log} 2>&1"


rule gate_performance_fit:   # the trained models and every trial of the tuning against the stored ones
    input: gate="tests/gates/gate_performance_fit.py", models="results/paper_full/models/performance", tuned="results/paper_full/models/tuning"
    output: "workflow/logs/gate_performance_fit.txt"
    log: "workflow/logs/gate_performance_fit.log"
    shell: "{PY} {input.gate} {input.models} {input.tuned} > {log} 2>&1 && cp {log} {output}"
