# Gates of Parts 2 and 3 (docs/design/04_scheduling.md, 07_prediction.md): the new code against the paper's stored run, every
# instance and batch of validation and test, exact. Gates A-C take their predictions from Part 3's prediction package (models in
# data/processed/models); gate_performance reads the parent repository for its reference side only. Not in the default target.
# Each keeps its log; a failed gate fails its rule.
import glob

GATES = {"gate_timing": "tests/gates/gate_timing.py",            # 1-3: predicted F, s; margins; B'
         "gate_performance": "tests/gates/gate_performance.py",  # 4-5: weights; curves and possible profiles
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
         "gate_oracle": "tests/gates/gate_oracle.py"}            # the oracle over every N (design note 21)
ALONE = ["gate_oracle"]   # its solves have a wall-clock limit: not in `gates`, run it by itself on a quiet machine
# The refit's gate (gate_timing_fit.py --refit <folder>) takes the fit's folder as an argument: rule timing_models_gate in models.smk.


rule gates:
    input: expand("workflow/logs/{gate}.txt", gate=[g for g in GATES if g not in ALONE])


def gate_inputs(w):
    return [GATES[w.gate], "tests/gates/common.py", "data/results/run/protocol.json", "data/results/numbers/batches.csv.gz",
            *sorted(glob.glob("src/qubo_portfolio/**/*.py", recursive=True))]   # any code change reruns the gates


rule gate:
    input: gate_inputs
    output: "workflow/logs/{gate}.txt"
    wildcard_constraints: gate="gate_[a-z_]+"
    log: "workflow/logs/{gate}.log"
    shell: "{PY} {input[0]} > {log} 2>&1 && cp {log} {output}"
