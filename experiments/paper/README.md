# The paper's experiments

One folder per experiment (design note 29). Each is a chain of small scripts connected by files; the methods are in `src/`.

| Command (from the repository's folder) | What it does |
|---|---|
| `.venv/bin/snakemake -s workflow/Snakefile --cores 4 paper_quick` | plans and simulates every batch from the stored profiles and the stored models; trains nothing |
| `.venv/bin/snakemake -s workflow/Snakefile --cores 4 paper_check` | the same, then compares everything with the results stored with the paper, exactly |

`paper_full`, which trains the models again first, follows once their training is in this repository. No idle machine is needed: call times
and decision times are the stored measurements.

| Folder | Paper | Results |
|---|---|---|
| `objectives` | App. C, "Planning objective and number of calls" | `results/<version>/objectives/{validation,report}` |

The main comparison, twice as many jobs as devices, the oracle and the live runs follow; their checks are in `tests/gates/`.

What a result was made from, back to the measured data:

    .venv/bin/python -m qubo_portfolio.evaluation.experiment.provenance results/paper_quick/objectives/report
