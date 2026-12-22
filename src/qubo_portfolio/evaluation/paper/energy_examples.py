"""Seven jobs of the live run of 16 December in energies (paper, App. C): the static portfolio and the local search on CPU and GPU at 1 s,
the energy each job reports (11th lowest of its draws) and its best draw. Job values, not batch losses."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from ...scheduling.problem import RANK
from ..live import Sent, read_calls
from .style import row, tabular

JOBS = ("g000418", "g001249", "g000922", "g001047", "g001128", "g000931", "g003180")
LAYOUT, DEADLINE_MS = "cpu_gpu", 1000
FOLDERS = {"static": "static__recipe__cpu_gpu", "LS": "et_q_plain__cp_Et__cpu_gpu"}
COLUMNS = ["batch", "static_draws", "static_11", "static_best", "LS_draws", "LS_11", "LS_best", "C_Q", "gain_11", "gap_gain_11", "gain_best", "gap_gain_best"]


def pooled_energies(folder: Path, sent: Sequence[Sent], jobs: Iterable[str], bounds: Mapping[str, tuple[float, float]]) -> dict[str, tuple[str, np.ndarray]]:
    """{job: (its batch, the sorted finite energies of its calls that were read)} at the examples' deadline."""
    keep, out = set(jobs), {}
    at = [b for b in sent if b.batch.deadline_ms == DEADLINE_MS and keep & set(b.batch.jobs)]
    read: dict[tuple[str, str], list[int]] = {}
    for c in read_calls(folder, at, bounds):
        if c["read"] and c["job"] in keep:
            read.setdefault((c["batch"], c["job"]), []).append(c["k"])
    for (batch, job), ks in read.items():
        with np.load(folder / "batches" / batch.replace("|", "_") / "energies.npz") as E:
            x = np.concatenate([E[f"{job}|{k}"] for k in ks])
        out[job] = batch, np.sort(x[np.isfinite(x)])
    return out


def examples(pools: Mapping[str, Mapping[str, tuple[str, np.ndarray]]], scales: Mapping[str, float]) -> pd.DataFrame:
    """job x COLUMNS, smallest coefficient scale C_Q first. pools: per policy (keys of FOLDERS) `pooled_energies`. A gain is the static
    portfolio's energy minus the local search's; a gap gain is the gain over C_Q."""
    rows = {}
    for job in JOBS:
        batch, r = pools["static"][job][0], {}
        if pools["LS"][job][0] != batch:
            raise ValueError(f"{job}: other batches under the two policies")
        for name in FOLDERS:
            E = pools[name][job][1]
            r |= {f"{name}_draws": len(E), f"{name}_11": float(E[RANK - 1]), f"{name}_best": float(E[0])}
        r["C_Q"] = scales[job]
        for what in ("11", "best"):
            r[f"gain_{what}"] = r[f"static_{what}"] - r[f"LS_{what}"]
            r[f"gap_gain_{what}"] = r[f"gain_{what}"] / r["C_Q"]
        rows[job] = {"batch": batch, **r}
    return cast(pd.DataFrame, pd.DataFrame.from_dict(rows, orient="index")[COLUMNS]).rename_axis("job").sort_values("C_Q")


def _energy(v: float, signed: bool = False) -> str:
    return "$" + (f"{v:+,.0f}" if signed and v else f"{v:,.0f}").replace(",", "{,}") + "$"


def table(x: pd.DataFrame) -> str:
    rows = [row([rf"\texttt{{{job}}}", _energy(C), _energy(a), _energy(b), _energy(g, True), f"${1000 * d:+.4f}$" if d else "$0.0000$", _energy(best, True)])
            for job, C, a, b, g, d, best in zip(x.index, x.C_Q, x.static_11, x.LS_11, x.gain_11, x.gap_gain_11, x.gain_best)]
    head = [r" & & \multicolumn{4}{c}{11th lowest energy} & best draw \\", r"\cmidrule(lr){3-6}\cmidrule(l){7-7}",
            r"instance & $\scale_{\Prob}$ & static & local search & gain & gain$/\scale_{\Prob}\times 10^{3}$ & gain \\"]
    return tabular("lrrrrrr", head, rows)
