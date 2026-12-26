# The paper's experiments

One folder per experiment. Each is a chain of small scripts connected by files; the methods are in `src/`.

| Command (from the repository's folder) | What it does |
|---|---|
| `.venv/bin/snakemake -s workflow/Snakefile --cores 4 paper_quick` | plans and simulates every batch from the stored profiles and the stored models; trains nothing |
| `.venv/bin/snakemake -s workflow/Snakefile --cores 4 paper_check` | the same, then compares everything with the results stored with the paper, exactly |

`paper_full` does the same with instances, features and models made again, and `paper_full_check` compares. No idle machine is needed: call times
and decision times are the stored measurements.

| Folder | Paper | Results |
|---|---|---|
| `objectives` | App. C, "Planning objective and number of calls" | `results/<version>/objectives/{validation,report}` |
| `main` | Sec. 6 and App. C, the comparison of the 29 methods | `results/<version>/main/{validation,test,report}` |
| `double_load` | Sec. 6 "Decision overhead and batch size", App. C: twice as many jobs as devices | `results/<version>/double_load/{validation,test,report}` |
| `oracle` | App. B, the best possible plan of every test batch | `results/<version>/oracle/{test,report}` |
| `live` | Sec. 6 "Live execution", the December runs scored from the devices' stored energies | `results/<version>/live/{validation,test,report}` |

`report` makes the paper's tables, figures, numbers and conclusions from the results of all five, into `results/<version>/paper/` (its own README).

What a result was made from, back to the measured data:

    .venv/bin/python -m qubo_portfolio.evaluation.experiment.provenance results/paper_quick/objectives/report
