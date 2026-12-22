# Models (Part 3, design note 17): the timing models refitted from the measurement runs of datasets/timing_*.json, into a new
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


rule timing_models_gate:   # the refit against the stored models and the run's files (tests/gates/gate_timing_fit.py)
    input: refit="data/results/refit/timing_{date}", gate="tests/gates/gate_timing_fit.py", code=TIMING_FIT_CODE
    output: "workflow/logs/timing_models_gate_{date}.txt"
    wildcard_constraints: date=r"\d{4}-\d{2}-\d{2}"
    log: "workflow/logs/timing_models_gate_{date}.log"
    shell: "{PY} {input.gate} --refit {input.refit} > {log} 2>&1 && cp {log} {output}"
