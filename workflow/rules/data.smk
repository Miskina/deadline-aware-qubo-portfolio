# Data: the index of the units under data/ and their verification (Part 1).
# Packing for upload, the start states and the loaders' gate follow (docs/PROGRESS.md).


rule data_status:   # the state of every data unit, as text
    input: "data/INDEX.csv"
    output: "workflow/logs/data_status.txt"
    shell: "{PY} -m qubo_portfolio.data.index status > {output}"


rule data_verify:   # every file under data/ against the hashes of the index
    input: "data/INDEX.csv", "data/FILES.csv.gz"
    output: "workflow/logs/data_verify.txt"
    shell: "{PY} -m qubo_portfolio.data.index verify --hash > {output}.part; mv {output}.part {output}"


rule datasets_check:   # every file a data set description needs is in the index
    input: "data/INDEX.csv", "data/FILES.csv.gz", expand("datasets/{name}.json", name=["instances", "paper", "batches", "live", "device_check", "timing_m1", "timing_m2", "timing_fpga"])
    output: "workflow/logs/datasets_check.txt"
    shell: "{PY} -m qubo_portfolio.data.datasets check > {output}.part; mv {output}.part {output}"
