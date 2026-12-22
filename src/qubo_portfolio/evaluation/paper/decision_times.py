"""The chosen policy's measured decision times (paper, App. C "Decision time"): their parts, the time charged for them (D-hat), and
the simulated plans run again from the end of a decision that took longer."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import pandas as pd

from ...execution import simulate
from ...scheduling.problem import Batch, Plan
from ...scheduling.sequencing import LaunchOrder
from .style import LAYOUTS, row, tabular

PARTS = {"Features": ("features_max_ms",), "Timing": ("timing_ms",), "Quality": ("predictor_ms",), "Planning": ("assemble_ms", "solve_ms")}


@dataclass(frozen=True)
class Delayed:
    """What a late start did to one planned batch: calls read at fewer iterations, and jobs that had draws and lost them all."""
    shortened: int
    lost: int


def excess_ms(decisions: pd.DataFrame) -> pd.Series:
    """Measured minus charged decision time."""
    return decisions.D_star_ms - decisions.D_hat_ms


def _with_draws(done: Sequence[simulate.Executed]) -> set[str]:
    return {e.job for e in done if e.N_read >= 0}


def delayed(plan: Plan, batch: Batch, measured: simulate.Measured, start_ms: float) -> Delayed:
    """The planned lists run from the charged decision time and again from start_ms (never earlier)."""
    schedule = LaunchOrder().schedule(plan, batch)
    planned = simulate.run(schedule, batch, measured)
    late = simulate.run(replace(schedule, start_ms=max(start_ms, schedule.start_ms)), batch, measured)
    return Delayed(sum(b.N_read < a.N_read for a, b in zip(planned, late, strict=True)), len(_with_draws(planned) - _with_draws(late)))


def table(decisions: pd.DataFrame) -> str:
    """Medians of the parts and totals, ms; how often the measured time exceeds the charged one, and by how much (95th percentile)."""
    d = decisions.assign(excess=excess_ms(decisions), **{k: sum(decisions[c] for c in v) for k, v in PARTS.items()})
    rows = []
    for layout, name in LAYOUTS.items():
        g = d.loc[d.layout == layout]
        values = [*(g[k].median() for k in (*PARTS, "D_hat_ms", "D_star_ms")), g.D_star_ms.quantile(.95),
                  100 * (g.excess > 0).mean(), g.excess.clip(lower=0).quantile(.95)]
        rows.append(row([name, str(len(g)), *(f"{v:.1f}" for v in values)]))
    head = [r" & & \multicolumn{4}{c}{Component medians} & \multicolumn{3}{c}{Total time} & \multicolumn{2}{c}{Overrun} \\",
            r"\cmidrule(lr){3-6}\cmidrule(lr){7-9}\cmidrule(lr){10-11}",
            r"Layout & Batches & Features & Timing & Quality & Planning & $\Dhat$ & $\Dact$ & p95 & Share (\%) & p95 \\"]
    return tabular("lrrrrrrrrrr", head, rows)
