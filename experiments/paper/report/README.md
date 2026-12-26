# The paper's tables, figures, numbers and conclusions

Made from one results folder, `results/<version>`, with the results of the five experiments in it. The report of the paper's own results
(`results/stored`) and of recomputed ones is made by the same scripts.

| Command (from the repository's folder) | Writes into `results/<version>/paper` |
|---|---|
| `.venv/bin/python -m experiments.paper.report.tables results/<version>` | `tables/`: the 19 result tables, each as LaTeX (`.tex`) and as text (`.txt`) |
| `.venv/bin/python -m experiments.paper.report.figures results/<version>` | `figures/`: Figures 1, 2, 8, 9, 10 and 11, each as series (`.csv`) and drawing (`.pdf`) |
| `.venv/bin/python -m experiments.paper.report.numbers results/<version>` | `numbers.txt`: the 117 numbers of the text, with what each is and where it comes from |
| `.venv/bin/python -m experiments.paper.report.conclusions results/<version>` | `conclusions.txt`: every conclusion with its tests |

Each takes about a minute, and refuses to overwrite. `--out FOLDER` writes somewhere else.

The scripts do not read the paper's tables, figures or losses. Compare a report with the paper afterwards:

    .venv/bin/python tests/gates/gate_paper_tables.py results/<version>/paper

and in the same way `gate_paper_figures.py`, `gate_paper_numbers.py` and `gate_conclusions.py`.

Besides the results they read measurements (call times, decision times, the live runs, the device checks). Four things are results of the
paper that are not made again; the report marks them "from the paper's stored study":

- which of several equally bad jobs the paper took, for water-filling: one row of the table of bootstrap groups;
- the study of draws read more than once: five numbers;
- the intervals of the device check's shifts: one number;
- the five readings of Módos et al. on validation: one number.
