# Gates of Part 2 (docs/design/04_scheduling.md): the new scheduling and execution against the paper's stored run, every batch
# of validation and test, exact. They read the data (and gates B, C the TEMPORARY migration/stored_prediction.py until Part 3);
# not in the default target. Each keeps its log; a failed gate fails its rule.

GATES = {"gate_a": "tests/gates/gate_a_execution.py",     # execution and reader: values, launches, reported losses
         "gate_b": "tests/gates/gate_b_waterfill.py",     # water-filling: plans before and after sharing
         "gate_c": "tests/gates/gate_c_local_search.py"}  # local search: calls, expected regrets, V-hat, moves


rule gates:
    input: expand("workflow/logs/{gate}.txt", gate=list(GATES))


rule gate:
    input: lambda w: [GATES[w.gate], "tests/gates/common.py", "data/results/run/protocol.json", "data/results/numbers/batches.csv.gz"]
    output: "workflow/logs/{gate}.txt"
    wildcard_constraints: gate="gate_[abc]"
    log: "workflow/logs/{gate}.log"
    shell: "{PY} {input[0]} > {log} 2>&1 && cp {log} {output}"
