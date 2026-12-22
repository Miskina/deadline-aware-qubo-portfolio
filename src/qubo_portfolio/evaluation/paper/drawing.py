"""Plain drawings of the paper's data figures from their series (the CSVs of the minimal data set and our plan of Figure 1). Same
data and layout as the paper's; the styling is matplotlib's and no pixel is compared.

    python -m qubo_portfolio.evaluation.paper.drawing --out FOLDER      Figures 2, 8, 9, 10, 11 from the stored series
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from ... import paths  # noqa: E402
from ...data.tables import read_exact  # noqa: E402
from .figures import Bar  # noqa: E402

COLORS = {"1 call": "#dce5ed", "2 calls, same algorithm": "#86b4d7", "2 calls, mixed algorithms": "#28659a", "3+ calls, same algorithm": "#efb66e",
          "3+ calls, mixed algorithms": "#b84b26", "tabu": "#b84b26", "SA": "#28659a", "bSB": "#dfaa39", "dSB": "#006f68",
          "2-3 tied": "#a2b7cb", "all four tied": "#e2e8ee"}


def plan(bars: Sequence[Bar], deadline_ms: float) -> Figure:
    """Figure 1: one bar per call on its device's time line."""
    fig, ax = plt.subplots(figsize=(7, 1.8), layout="constrained")
    devices, jobs = list(dict.fromkeys(b.device for b in bars)), list(dict.fromkeys(b.job for b in bars))
    for b in bars:
        y = devices.index(b.device)
        ax.barh(y, b.end_ms - b.start_ms, left=b.start_ms, color=f"C{jobs.index(b.job)}", edgecolor="white")
        ax.text((b.start_ms + b.end_ms) / 2, y, f"{b.job}\n{b.call.configuration}, N = {b.call.N}", ha="center", va="center", color="white", fontsize=7)
    ax.axvline(min(b.start_ms for b in bars), color="k", ls=":")
    ax.axvline(deadline_ms, color="k")
    ax.set(yticks=range(len(devices)), yticklabels=devices, xlabel="time (ms)", xlim=(0, 1.03 * deadline_ms))
    ax.invert_yaxis()
    return fig


def trace_and_profile(x: pd.DataFrame) -> Figure:
    """Figure 2: job loss along one long call and at calls of their own."""
    names = list(dict.fromkeys(x.algorithm))
    fig, axes = plt.subplots(1, len(names), figsize=(7, 2.6), sharey=True, layout="constrained", squeeze=False)
    for ax, name in zip(axes[0], names):
        g = x.loc[x.algorithm == name]
        ax.plot(g.N, g.trace_loss_pct, label="along one long call")
        g = g.dropna(subset=["profile_loss_pct"])
        ax.plot(g.N, g.profile_loss_pct, "o-", ms=3, label="a call of N iterations")
        ax.set(xscale="log", title=name, xlabel="iterations N")
    axes[0][0].set_ylabel("job loss (%)")
    axes[0][0].legend()
    return fig


def reductions(x: pd.DataFrame) -> Figure:
    """Figure 8: reduction in mean batch loss with its interval over families, a panel per change of policy."""
    panels = list(x.groupby("panel"))
    fig, axes = plt.subplots(1, len(panels), figsize=(7.4, 2.4), sharey=True, layout="constrained", squeeze=False)
    for ax, (_, g) in zip(axes[0], panels):
        m, y = g.reduction_mean_pp, range(len(g))
        ax.errorbar(m, y, xerr=(m - g.interval_low_pp, g.interval_high_pp - m), fmt="o", capsize=3)
        ax.axvline(0, color="k", lw=.8)
        ax.set_yticks(y, [f"{t:g} s" for t in g.deadline_s])
        ax.set_title(f"{g.first_policy.iloc[0]}\nto {g.second_policy.iloc[0]}", fontsize=8)
    axes[0][0].invert_yaxis()
    fig.supxlabel("reduction in mean batch loss (percentage points)", fontsize=9)
    return fig


def paired_changes(x: pd.DataFrame) -> Figure:
    """Figure 9: share of batches whose loss changes by more than a threshold against water-filling alone."""
    deadlines, directions = list(dict.fromkeys(x.deadline_s)), list(dict.fromkeys(x.direction))
    fig, axes = plt.subplots(len(directions), len(deadlines), figsize=(7.4, 3.6), sharex=True, sharey=True, layout="constrained", squeeze=False)
    for i, direction in enumerate(directions):
        for ax, t in zip(axes[i], deadlines):
            for start, g in x.loc[(x.direction == direction) & (x.deadline_s == t)].groupby("start", sort=False):
                ax.step(g.change_threshold_pp, g.share_of_batches_percent, where="post", label=start)
            ax.set(xscale="log", yscale="log", xlim=(.0008, 40), ylim=(.035, 55))
        axes[i][0].set_ylabel(f"{direction} (%)")
    for ax, t in zip(axes[0], deadlines):
        ax.set_title(f"{t:g} s")
    axes[0][0].legend(fontsize=6)
    fig.supxlabel("change (percentage points)", fontsize=9)
    return fig


def shares(x: pd.DataFrame, colors: Mapping[str, str] | None = None) -> Figure:
    """Figures 10 and 11: per pool and deadline the shares of the categories, stacked."""
    colors = COLORS if colors is None else colors
    pools = list(dict.fromkeys(x.pool))
    fig, axes = plt.subplots(1, len(pools), figsize=(7.3, 2.7), sharey=True, layout="constrained", squeeze=False)
    for ax, pool in zip(axes[0], pools):
        t = x.loc[x.pool == pool].pivot(index="deadline_s", columns="category", values="share_percent")
        left = pd.Series(0.0, index=t.index)
        for c in dict.fromkeys(x.category):
            ax.barh(range(len(t)), t[c], left=left, color=colors[c], label=c)
            left += t[c]
        ax.set_yticks(range(len(t)), [f"{s:g} s" for s in t.index])
        ax.set(title=pool, xlim=(0, 100), xlabel="share (%)")
    axes[0][0].invert_yaxis()
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="outside lower center", ncol=3, fontsize=7, frameon=False)
    return fig


STORED = {"Figure_02_profile_trace": trace_and_profile, "Figure_08_policy_effects": reductions, "Figure_09_paired_changes": paired_changes,
          "Figure_10_call_allocation": shares, "Figure_11_single_call_winners": shares}


def write(folder: Path) -> list[Path]:
    """Every figure of STORED drawn into the folder as PDF."""
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for name, draw in STORED.items():
        fig = draw(read_exact(paths.PAPER_FIGURES / f"{name}.csv"))
        out.append(folder / f"{name}.pdf")
        fig.savefig(out[-1])
        plt.close(fig)
    return out


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--out", type=Path, required=True)
    for file in write(a.parse_args().out):
        print(file)


if __name__ == "__main__":
    main()
