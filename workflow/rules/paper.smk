# The paper's experiments (docs/design/29_paper_experiments.md), each a chain of scripts connected by files:
#   results/<version>/<experiment>/<split>    batch and job tables:  run.py (paper_quick), or stored.py (stored: the paper's own results)
#   results/<version>/<experiment>/report     its tables and conclusions:  report.py
# Every folder has a manifest.json with what it was made from; follow it back with
#   python -m qubo_portfolio.evaluation.experiment.provenance results/paper_quick/objectives/report
import glob

EXPERIMENTS = ["objectives"]   # double_load, oracle, live and main follow
RUN_THREADS = 4


def code(*folders):
    return [p for f in folders for p in sorted(glob.glob(f"src/qubo_portfolio/{f}/**/*.py", recursive=True))]


SHARED = [*code("data", "evaluation/experiment", "evaluation/results"), "src/qubo_portfolio/gap.py", "src/qubo_portfolio/paths.py", "src/qubo_portfolio/evaluation/loss.py"]
PLANNING = [*code("prediction", "scheduling", "execution"), "src/qubo_portfolio/evaluation/double_load.py"]


rule paper_quick:   # every batch planned and simulated from the stored models, then tables and conclusions; nothing is trained
    input: expand("results/paper_quick/{e}/report", e=EXPERIMENTS)


rule paper_check:   # compared with the paper's stored results
    input: expand("workflow/logs/check_{e}.txt", e=EXPERIMENTS)


rule objectives_stored:
    input: "experiments/paper/objectives/stored.py", "experiments/paper/objectives/setup.py", "data/INDEX.csv", SHARED
    output: directory("results/stored/objectives/validation")
    threads: RUN_THREADS
    shell: "{PY} -m experiments.paper.objectives.stored {output} --workers {threads}"


rule objectives_run:   # 18 min with 4 workers; a stopped run goes on where it was
    input: "experiments/paper/objectives/run.py", "experiments/paper/objectives/setup.py", "data/INDEX.csv", SHARED, PLANNING
    output: directory("results/paper_quick/objectives/validation")
    threads: RUN_THREADS
    log: "workflow/logs/run_objectives.log"
    shell: "OMP_NUM_THREADS=1 {PY} -m experiments.paper.objectives.run {output} --workers {threads} > {log} 2>&1"


rule experiment_report:
    input:
        results="results/{version}/{experiment}/validation",
        code=lambda w: [*sorted(glob.glob(f"experiments/paper/{w.experiment}/*.py")), *code("evaluation/conclusions", "evaluation/statistics")],
    output: directory("results/{version}/{experiment}/report")
    shell: "{PY} -m experiments.paper.{wildcards.experiment}.report {input.results} {output}"


rule experiment_check:
    input: "tests/gates/gate_experiment.py", "results/stored/{experiment}/report", "results/paper_quick/{experiment}/report"
    output: "workflow/logs/check_{experiment}.txt"
    log: "workflow/logs/check_{experiment}.log"
    shell: "{PY} {input[0]} {wildcards.experiment} results/stored results/paper_quick > {log} 2>&1 && cp {log} {output}"
