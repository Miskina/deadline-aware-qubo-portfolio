# Gates of Parts 2 and 3 (docs/design/04_scheduling.md, 07_prediction.md): the new code against the paper's stored run, every
# instance and batch of validation and test, exact. Gates A-C take their predictions from Part 3's prediction package (models in
# data/processed/models). Not in the default target.
# Each keeps its log; a failed gate fails its rule.
import glob

GATES = {"gate_timing": "tests/gates/gate_timing.py",            # 1-3: predicted F, s; margins; B'
         "gate_weights": "tests/gates/gate_weights.py",          # 4: the forest's and the kNN's weights
         "gate_a": "tests/gates/gate_a_execution.py",            # execution and reader: values, launches, reported losses
         "gate_b": "tests/gates/gate_b_waterfill.py",            # water-filling: plans before and after sharing
         "gate_c": "tests/gates/gate_c_local_search.py",         # local search: calls, expected regrets, V-hat, moves
         "gate_one_call": "tests/gates/gate_one_call.py",        # greedy, job by job, queues, SBS, greedy start (design note 16)
         "gate_evaluation": "tests/gates/gate_evaluation.py",    # results tables, losses, export, statistics (design note 14)
         "gate_starts": "tests/gates/gate_starts.py",            # local search from the empty start and its first pass (design note 15)
         "gate_training_mean": "tests/gates/gate_training_mean.py",   # best_single x minmax_wf; mean_copies (design note 15)
         "gate_pairs_first": "tests/gates/gate_pairs_first.py",  # best pair first, Módos adapted (design note 18)
         "gate_static": "tests/gates/gate_static.py",            # static portfolio: tuning, calls, values (design note 19)
         "gate_reference": "tests/gates/gate_reference.py",      # reachable best; Figure 11 (design note 20)
         "gate_selection": "tests/gates/gate_selection.py",      # selection over the seven candidates (design note 20)
         "gate_main_table": "tests/gates/gate_main_table.py",    # main table; the 29-method export (design note 23)
         "gate_live": "tests/gates/gate_live.py",                # live readings from the stored energies (design note 25)
         "gate_double_load": "tests/gates/gate_double_load.py",  # twice as many jobs as devices (design note 22)
         "gate_objectives": "tests/gates/gate_objectives.py",    # the local search under other objectives (design note 24)
         "gate_paper_tables": "tests/gates/gate_paper_tables.py",    # the paper's table files, line by line (design note 26)
         "gate_paper_figures": "tests/gates/gate_paper_figures.py",  # the data of Figures 1, 2 and 10 (design note 26)
         "gate_paper_numbers": "tests/gates/gate_paper_numbers.py",  # 117 numbers printed in the text (design note 26)
         "gate_conclusions": "tests/gates/gate_conclusions.py",      # the paper's conclusions: every hypothesis's verdict (design note 28)
         "gate_oracle": "tests/gates/gate_oracle.py"}            # the oracle over every N (design note 21)
ALONE = ["gate_oracle", "gate_double_load", "gate_objectives"]   # full studies, about 6, 12 and 18 min with 4 workers: not in `gates`; no idle machine needed
# The refit's gate (gate_timing_fit.py --refit <folder>) takes the fit's folder as an argument: rule timing_models_gate in models.smk.


rule gates:
    input: expand("workflow/logs/{gate}.txt", gate=[g for g in GATES if g not in ALONE])


def gate_inputs(w):
    own = [f"tests/gates/{f}" for f in ("paper_inputs.py", "conclusions_expected.txt")] if w.gate.startswith(("gate_paper", "gate_conclusions")) else []
    return [GATES[w.gate], "tests/gates/common.py", *own, "data/INDEX.csv", "data/FILES.csv.gz", *sorted(glob.glob("datasets/*.json")),
            *sorted(glob.glob("src/qubo_portfolio/**/*.py", recursive=True))]   # any change of the code or of the data's index reruns the gates


rule gate:
    input: gate_inputs
    output: "workflow/logs/{gate}.txt"
    wildcard_constraints: gate="gate_[a-z_]+"
    log: "workflow/logs/{gate}.log"
    shell: "{PY} {input[0]} > {log} 2>&1 && cp {log} {output}"
