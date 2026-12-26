# The paper's experiments, each a chain of scripts connected by files:
#   results/<version>/<experiment>/<split>    batch and job tables:  run.py (paper_quick), or stored.py (stored: the paper's own results)
#   results/<version>/<experiment>/report     its tables and conclusions:  report.py
# Every folder has a manifest.json with what it was made from; follow it back with
#   python -m qubo_portfolio.evaluation.experiment.provenance results/paper_quick/objectives/report
import glob
import time

SPLITS = {"objectives": ["validation"], "main": ["validation", "test"], "double_load": ["validation", "test"], "oracle": ["test"], "live": ["validation", "test"]}
EXPERIMENTS = list(SPLITS)
RUN_THREADS = 4


def code(*folders):
    return [p for f in folders for p in sorted(glob.glob(f"src/qubo_portfolio/{f}/**/*.py", recursive=True))]


SHARED = [*DATASETS, *code("data", "evaluation/experiment", "evaluation/results"), "src/qubo_portfolio/gap.py", "src/qubo_portfolio/paths.py", "src/qubo_portfolio/evaluation/loss.py"]
PLANNING = [*code("features", "prediction", "scheduling", "execution"), "src/qubo_portfolio/evaluation/double_load.py"]
MAIN = [*code("fitting"), "src/qubo_portfolio/evaluation/export.py", "src/qubo_portfolio/evaluation/main_table.py"]


rule paper_quick:   # every batch planned and simulated from the stored models, then tables and conclusions; nothing is trained
    input: expand("results/paper_quick/{e}/report", e=EXPERIMENTS), expand("results/paper_quick/paper/{part}", part=["tables", "figures", "numbers.txt", "conclusions.txt"])


rule paper_full:   # the same with the models trained again, the search for their hyperparameters included (workflow/rules/models.smk)
    input: expand("results/paper_full/{e}/report", e=EXPERIMENTS), expand("results/paper_full/paper/{part}", part=["tables", "figures", "numbers.txt", "conclusions.txt"])


rule paper_full_check:   # the trained models and the results made with them, compared with the paper's
    input: "workflow/logs/gate_instances.txt", "workflow/logs/gate_features.txt", "workflow/logs/gate_timing_fit_full.txt", "workflow/logs/gate_performance_fit.txt", expand("workflow/logs/check_full_{e}.txt", e=EXPERIMENTS), expand("workflow/logs/report_{v}_{part}.txt", v=["stored", "paper_full"], part=["tables", "figures", "numbers", "conclusions"])


rule paper_check:   # compared with the paper's stored results
    input: expand("workflow/logs/check_{e}.txt", e=EXPERIMENTS), expand("workflow/logs/report_{v}_{part}.txt", v=["stored", "paper_quick"], part=["tables", "figures", "numbers", "conclusions"])


rule objectives_stored:
    input: "experiments/paper/objectives/stored.py", "experiments/paper/objectives/setup.py", "data/INDEX.csv", SHARED
    output: directory("results/stored/objectives/validation")
    threads: RUN_THREADS
    shell: "{PY} -m experiments.paper.objectives.stored {output} --workers {threads}"


rule objectives_run:   # 18 min with 4 workers; a stopped run goes on where it was
    input: "experiments/paper/objectives/run.py", "experiments/paper/objectives/setup.py", "data/INDEX.csv", SHARED, PLANNING
    output: directory("results/paper_quick/objectives/validation")
    threads: RUN_THREADS
    params: models="data/processed/models", features="data/processed/features"
    log: "workflow/logs/run_objectives.log"
    shell: "OMP_NUM_THREADS=1 {PY} -m experiments.paper.objectives.run {output} --models {params.models} --features {params.features} --workers {threads} > {log} 2>&1"


use rule objectives_run as objectives_run_full with:
    input: rules.objectives_run.input, "results/paper_full/models/timing", "results/paper_full/models/performance", "results/paper_full/features"
    output: directory("results/paper_full/objectives/validation")
    params: models="results/paper_full/models", features="results/paper_full/features"
    log: "workflow/logs/run_full_objectives.log"


rule main_stored:
    input: "experiments/paper/main/stored.py", "experiments/paper/main/setup.py", "data/INDEX.csv", SHARED, MAIN
    output: directory("results/stored/main/{split}")
    wildcard_constraints: split="validation|test"
    threads: RUN_THREADS
    params: experiment="main"
    shell: "{PY} -m experiments.paper.{params.experiment}.stored {output} --workers {threads}"


rule main_run:   # all 29 methods; a stopped run goes on where it was
    input: "experiments/paper/main/run.py", "experiments/paper/main/setup.py", "data/INDEX.csv", SHARED, PLANNING, MAIN
    output: directory("results/paper_quick/main/{split}")
    wildcard_constraints: split="validation|test"
    threads: RUN_THREADS
    params: experiment="main", models="data/processed/models", features="data/processed/features"
    log: "workflow/logs/run_main_{split}.log"
    shell: "OMP_NUM_THREADS=1 {PY} -m experiments.paper.{params.experiment}.run {output} --models {params.models} --features {params.features} --workers {threads} > {log} 2>&1"


rule main_run_full:   # the static portfolio is chosen again as well
    input: rules.main_run.input, "results/paper_full/models/timing", "results/paper_full/models/performance", "results/paper_full/features", recipes="results/paper_full/models/static_portfolio"
    output: directory("results/paper_full/main/{split}")
    wildcard_constraints: split="validation|test"
    threads: RUN_THREADS
    params: experiment="main"
    log: "workflow/logs/run_full_main_{split}.log"
    shell: "OMP_NUM_THREADS=1 {PY} -m experiments.paper.{params.experiment}.run {output} --models results/paper_full/models --features results/paper_full/features --recipes {input.recipes}/recipes.csv --workers {threads} > {log} 2>&1"


DOUBLE = ["experiments/paper/double_load/setup.py", "experiments/paper/main/setup.py"]


use rule main_stored as double_load_stored with:
    input: "experiments/paper/double_load/stored.py", DOUBLE, "data/INDEX.csv", SHARED, MAIN, "src/qubo_portfolio/evaluation/double_load.py"
    output: directory("results/stored/double_load/{split}")
    params: experiment="double_load"


use rule main_run as double_load_run with:   # six methods, twice as many jobs as devices
    input: "experiments/paper/double_load/run.py", DOUBLE, "data/INDEX.csv", SHARED, PLANNING, MAIN
    output: directory("results/paper_quick/double_load/{split}")
    params: experiment="double_load", models="data/processed/models", features="data/processed/features"
    log: "workflow/logs/run_double_load_{split}.log"


use rule main_run_full as double_load_run_full with:
    input: rules.double_load_run.input, "results/paper_full/models/timing", "results/paper_full/models/performance", "results/paper_full/features", recipes="results/paper_full/models/static_portfolio_double"
    output: directory("results/paper_full/double_load/{split}")
    params: experiment="double_load"
    log: "workflow/logs/run_full_double_load_{split}.log"


rule oracle_stored:   # the stored plans, simulated
    input: "experiments/paper/oracle/stored.py", "experiments/paper/oracle/setup.py", "data/INDEX.csv", SHARED, PLANNING, MAIN, "src/qubo_portfolio/evaluation/oracle.py"
    output: directory("results/stored/oracle/test")
    threads: RUN_THREADS
    log: "workflow/logs/stored_oracle.log"
    shell: "OMP_NUM_THREADS=1 {PY} -m experiments.paper.oracle.stored {output} --workers {threads} > {log} 2>&1"


rule oracle_run:   # the best possible plans; the models play no part
    input: "experiments/paper/oracle/run.py", "experiments/paper/oracle/setup.py", "data/INDEX.csv", SHARED, PLANNING, MAIN, "src/qubo_portfolio/evaluation/oracle.py"
    output: directory("results/{version}/oracle/test")
    wildcard_constraints: version="paper_quick|paper_full"
    threads: RUN_THREADS
    log: "workflow/logs/run_{version}_oracle.log"
    shell: "OMP_NUM_THREADS=1 {PY} -m experiments.paper.oracle.run {output} --workers {threads} > {log} 2>&1"


rule live_stored:
    input: "experiments/paper/live/stored.py", "experiments/paper/live/setup.py", "data/INDEX.csv", SHARED, MAIN
    output: directory("results/stored/live/{split}")
    wildcard_constraints: split="validation|test"
    shell: "{PY} -m experiments.paper.live.stored {output}"


rule live_run:   # the December runs scored from the devices' energies; nothing is planned or sent
    input: "experiments/paper/live/run.py", "experiments/paper/live/setup.py", "data/INDEX.csv", SHARED, PLANNING, MAIN, "src/qubo_portfolio/evaluation/live.py"
    output: directory("results/{version}/live/{split}")
    wildcard_constraints: version="paper_quick|paper_full", split="validation|test"
    threads: RUN_THREADS
    log: "workflow/logs/run_{version}_live_{split}.log"
    shell: "{PY} -m experiments.paper.live.run {output} --workers {threads} > {log} 2>&1"


rule experiment_report:
    input:
        results=lambda w: expand("results/{v}/{e}/{s}", v=w.version, e=w.experiment, s=SPLITS[w.experiment]) + ([f"results/{w.version}/main/test"] if w.experiment in ("double_load", "oracle") else []),
        code=lambda w: [*sorted(glob.glob(f"experiments/paper/{w.experiment}/*.py")), *code("evaluation/conclusions", "evaluation/statistics"), *(MAIN if w.experiment == "main" else [])],
    output: directory("results/{version}/{experiment}/report")
    wildcard_constraints: experiment="|".join(EXPERIMENTS)
    shell: "{PY} -m experiments.paper.{wildcards.experiment}.report {input.results} {output}"


rule experiment_check:
    input: "tests/gates/gate_experiment.py", "results/stored/{experiment}/report", "results/paper_quick/{experiment}/report"
    output: "workflow/logs/check_{experiment}.txt"
    wildcard_constraints: experiment="|".join(EXPERIMENTS)
    params: new="results/paper_quick"
    log: "workflow/logs/check_{experiment}.log"
    shell: "{PY} {input[0]} {wildcards.experiment} results/stored {params.new} > {log} 2>&1 && cp {log} {output}"


use rule experiment_check as experiment_check_full with:
    input: "tests/gates/gate_experiment.py", "results/stored/{experiment}/report", "results/paper_full/{experiment}/report"
    output: "workflow/logs/check_full_{experiment}.txt"
    params: new="results/paper_full"
    log: "workflow/logs/check_full_{experiment}.log"


# The paper's tables, figures, numbers and conclusions, from the results of one version (experiments/paper/report)
REPORT = {"tables": "gate_paper_tables", "figures": "gate_paper_figures", "numbers": "gate_paper_numbers", "conclusions": "gate_conclusions"}
VERSIONS = "stored|paper_quick|paper_full"


def report_input(w):
    own = [f"results/paper_full/{x}" for x in ("features", *(f"models/{m}" for m in ("timing", "performance", "tuning", "static_portfolio")))]
    return [*[f"results/{w.version}/{e}/{s}" for e in EXPERIMENTS for s in SPLITS[e]], "results/stored/main/test", *(own if w.version == "paper_full" else []),
            "data/INDEX.csv", *DATASETS, *sorted(glob.glob("experiments/paper/report/*.py")), *code("")]


rule paper_report_files:   # about a minute each
    input: report_input
    output: directory("results/{version}/paper/{part}")
    wildcard_constraints: version=VERSIONS, part="tables|figures"
    threads: RUN_THREADS
    log: "workflow/logs/report_{version}_{part}_made.log"
    shell: "OMP_NUM_THREADS=1 {PY} -m experiments.paper.report.{wildcards.part} results/{wildcards.version} --workers {threads} > {log} 2>&1"


rule paper_report_texts:
    input: report_input
    output: multiext("results/{version}/paper/{part}", ".txt", ".csv", ".manifest.json")
    wildcard_constraints: version=VERSIONS, part="numbers|conclusions"
    threads: RUN_THREADS
    log: "workflow/logs/report_{version}_{part}_made.log"
    shell: "OMP_NUM_THREADS=1 {PY} -m experiments.paper.report.{wildcards.part} results/{wildcards.version} --workers {threads} > {log} 2>&1"


def report_files(version, part):
    folder = f"results/{version}/paper/{part}"
    return [folder] if part in ("tables", "figures") else [folder + end for end in (".txt", ".csv", ".manifest.json")]


rule report_check:   # one part of a report compared with the paper
    input:
        gate=lambda w: f"tests/gates/{REPORT[w.part]}.py",
        made=lambda w: report_files(w.version, w.part),
        paper=["tests/gates/paper_inputs.py", "tests/gates/common.py", "tests/gates/conclusions_expected.txt", "tests/gates/paper_numbers_expected.csv", *sorted(glob.glob("tests/gates/paper_typed_tables/*.tex"))],
    output: "workflow/logs/report_{version}_{part}.txt"
    wildcard_constraints: version=VERSIONS, part="|".join(REPORT)
    params: always=time.time()   # never taken from an earlier run: it also checks that every file of the report is still there as it was made
    log: "workflow/logs/report_{version}_{part}.log"
    shell: "{PY} {input.gate} results/{wildcards.version}/paper > {log} 2>&1 && cp {log} {output}"
