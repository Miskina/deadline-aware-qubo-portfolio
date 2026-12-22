# Verification of the data the paper rests on (docs/design/03_verify.md): one script per claim in verify/, reports in
# data/results/verify/. Reads data only (no device); not in the default target. A failed check keeps its log and fails the rule.

rule verify_profile_grids:   # every stored profile's grid follows the paper's rule (design note 8); tabu re-selected from its long runs
    input:
        script="verify/profile_grids.py",
        code=["src/qubo_portfolio/measure/profile_builder.py", "src/qubo_portfolio/measure/paper_rule.py",
              "src/qubo_portfolio/measure/samplers.py"],
        jump_counts="data/raw/reproduction/profile_grids/jump_counts_2026-11-23.csv",
        bounds=expand("data/processed/bounds/{pool}.csv", pool=["mqlib", "generated"]),
        index="data/FILES.csv.gz"
    output: "data/results/verify/profile_grids.txt", "data/results/verify/profile_grids.csv"
    log: "workflow/logs/verify_profile_grids.log"
    shell: "{PY} {input.script} --report data/results/verify > {log} 2>&1"
