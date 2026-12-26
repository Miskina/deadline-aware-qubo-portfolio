"""The paper's data figures drawn from their series (`figures`, `change_figures`, `reachable`), with the paper's layout and colours."""
from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from ..reference import ALL, SEVERAL  # noqa: E402
from .change_figures import PANELS, STARTS  # noqa: E402
from .figures import CATEGORIES, Bar  # noqa: E402
from .style import CHOSEN, EMPTY, GREEDY, STATIC, WATER_FILLING  # noqa: E402

INK, TEAL, BLUE, RUST, GRID = "#183348", "#006f68", "#28659a", "#b84b26", "#dce4ec"
COMPUTER_MODERN = {   # Figures 1 and 2
    "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "legend.fontsize": 7.8, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "xtick.minor.width": .4, "ytick.minor.width": .4,
    "lines.linewidth": 1.2, "legend.frameon": False, "pdf.fonttype": 42, "savefig.pad_inches": .02}
PLAIN = {            # Figures 8 to 11
    "font.size": 9, "text.color": INK, "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "axes.spines.bottom": False, "xtick.major.size": 0, "ytick.major.size": 0, "pdf.fonttype": 42, "savefig.pad_inches": .04}

JOBS = ("#0072B2", "#E69F00", "#009E73", "#D55E00")
CALLS: Mapping[str, tuple[str, str]] = dict(zip(CATEGORIES, (("1 call", "#dce5ed"), ("2, same", "#86b4d7"), ("2, mixed", BLUE), ("3+, same", "#efb66e"), ("3+, mixed", RUST))))
WINNERS = {"tabu": ("tabu", RUST), "SA": ("SA", BLUE), "bSB": ("bSB", "#dfaa39"), "dSB": ("dSB", TEAL), SEVERAL: ("2–3 tied", "#a2b7cb"), ALL: ("All four tied", "#e2e8ee")}
EFFECTS = {"a": ("(a) Static portfolio → Local search", (0, .15, .30, .45), (-.031, .575)), "b": ("(b) Greedy assignment → Water-filling", (0, .08, .16, .24), (-.039, .267)),
           "c": ("(c) Water-filling → Local search", (0, .08, .16, .24), (-.039, .267))}
SHORT = {STATIC: "static", GREEDY: "greedy", WATER_FILLING: "WF", CHOSEN: "LS"}
CURVES = {STARTS[CHOSEN]: ("Water-filling start (chosen)", {"color": BLUE, "lw": 2.3}), STARTS[EMPTY]: ("Empty start", {"color": "#d9822b", "lw": 1.4, "ls": (0, (2.4, 1.4))})}


def save(figure: Figure, file: Path, look: Mapping[str, Any]) -> None:
    """As PDF, with the settings it was drawn with, and without its time of creation, so the same series give the same file."""
    with plt.rc_context(dict(look)):
        figure.savefig(file, metadata={"CreationDate": None}, bbox_inches="tight")
    plt.close(figure)


def plan(bars: Sequence[Bar], jobs: Sequence[str], deadline_ms: float) -> Figure:
    """Figure 1: a bar per call on its device's time line, a colour per job (in the order of `jobs`)."""
    devices = list(dict.fromkeys(b.device for b in bars))
    with plt.rc_context(COMPUTER_MODERN):
        fig, ax = plt.subplots(figsize=(6.3, 1.75))
        decision = min(b.start_ms for b in bars)
        ax.axvspan(0, decision, color="#e6e6e6", zorder=0)
        ax.text(decision / 2, 1.62, f"decision\n$\\hat D$ = {int(decision + .5)} ms", ha="center", va="center", fontsize=7.5)
        for b in bars:
            y, q = len(devices) - 1 - devices.index(b.device), jobs.index(b.job)
            ax.barh(y, b.end_ms - b.start_ms, left=b.start_ms, height=.62, color=JOBS[q], alpha=.30, edgecolor=JOBS[q], lw=1.1, zorder=2)
            ax.text((b.start_ms + b.end_ms) / 2, y, f"job {q + 1}: {b.call.configuration.split('/')[0]}, $N$ = {b.call.N:,}", ha="center", va="center", fontsize=7.8, zorder=3)
        ax.axvline(deadline_ms, color="black", lw=1)
        ax.text(deadline_ms, 1.62, " deadline $B$", ha="left", va="center", fontsize=7.5)
        ax.set_yticks(range(len(devices)), [d.upper() for d in reversed(devices)])
        ax.set(ylim=(-.5, 1.9), xlim=(0, 1.12 * deadline_ms), xlabel="time since the batch arrived (ms)")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    return fig


def trace_and_profile(x: pd.DataFrame) -> Figure:
    """Figure 2: job loss along one long call and of calls planned for N iterations. x: algorithm, N, trace_loss_pct, profile_loss_pct."""
    names = list(dict.fromkeys(x.algorithm))
    with plt.rc_context(COMPUTER_MODERN):
        fig, axes = plt.subplots(1, len(names), figsize=(6.3, 2.45), sharey=True, squeeze=False)
        for ax, name, letter in zip(axes[0], names, "abcd"):
            g = x.loc[x.algorithm == name]
            last, measured = int(g.N.max()), g.dropna(subset=["profile_loss_pct"])
            ax.plot(g.N, g.trace_loss_pct, color="#D55E00", lw=1.1, zorder=2, label=f"one run of {last:,} iterations")
            ax.plot(measured.N, measured.profile_loss_pct, color="#0072B2", lw=1, marker="o", ms=2.8, mfc="white", mew=.9, zorder=3, label="stored profile")
            ax.set(xscale="log", xlim=(.8, 1.25 * last), xlabel="iterations $N$")
            ax.set_title(f"({letter}) {name}", loc="left")
            ax.grid(True, which="major", lw=.3, color="#d0d0d0")
        axes[0][0].set_ylabel("loss (%)")
        handles, labels = axes[0][0].get_legend_handles_labels()
        axes[0][-1].legend(handles[::-1], labels[::-1], loc="upper right", handlelength=1.8, bbox_to_anchor=(1, 1.02))
        fig.tight_layout(w_pad=1.2)
    return fig


def policy_effects(x: pd.DataFrame) -> Figure:
    """Figure 8: reduction in mean batch loss with its interval over families, a panel per change of policy."""
    with plt.rc_context(PLAIN):
        fig, axes = plt.subplots(1, len(PANELS), figsize=(7.4, 2.45), sharey=True)
        fig.subplots_adjust(left=.065, right=.985, bottom=.22, top=.72, wspace=.12)
        for ax, (panel, (first, second)) in zip(axes, PANELS.items()):
            g, (title, ticks, limits) = x.loc[x.panel == panel], EFFECTS[panel]
            mean, low, high = (g[c].to_numpy() for c in ("reduction_mean_pp", "interval_low_pp", "interval_high_pp"))
            if low.min() < limits[0] or high.max() > limits[1]:   # the paper's axis; other results may need more room
                limits = min(limits[0], 1.05 * low.min()), max(limits[1], 1.05 * high.max())
            ax.text(.5, 1.24, title, transform=ax.transAxes, ha="center", weight="bold", fontsize=8)
            ax.set_title(rf"$(\bar{{\Lambda}}_{{\mathrm{{{SHORT[first]}}}}}-\bar{{\Lambda}}_{{\mathrm{{{SHORT[second]}}}}})$", pad=6, fontsize=11)
            _deadlines_down(ax, g.deadline_s)
            ax.set_xticks(ticks)
            ax.set_xlim(*limits)
            ax.grid(axis="x", color=GRID)
            ax.axvline(0, color=INK, lw=1)
            ax.errorbar(mean, range(len(g)), xerr=(mean - low, high - mean), fmt="o", ms=4.5, lw=1.5, capsize=3, color=TEAL)
        fig.text(.51, .008, "Reduction in mean batch loss (percentage points)", ha="center")
    return fig


def paired_changes(x: pd.DataFrame) -> Figure:
    """Figure 9: share of batches whose loss changes by more than a threshold against water-filling alone."""
    deadlines, directions = list(dict.fromkeys(x.deadline_s)), list(dict.fromkeys(x.direction))
    with plt.rc_context(PLAIN):
        fig, axes = plt.subplots(len(directions), len(deadlines), figsize=(7.4, 3.9), sharex=True, sharey=True, squeeze=False)
        fig.subplots_adjust(left=.085, right=.985, bottom=.14, top=.86, wspace=.14, hspace=.22)
        for direction, line in zip(directions, axes):
            for t, ax in zip(deadlines, line):
                for start, (label, look) in CURVES.items():
                    g = x.loc[(x.direction == direction) & (x.deadline_s == t) & (x.start == start)]
                    ax.step(g.change_threshold_pp, g.share_of_batches_percent, where="post", label=label, **look)
                ax.set(xscale="log", yscale="log", xlim=(.0008, 40), ylim=(.035, 55))
                ax.set_xticks([.001, .1, 10])
                ax.set_yticks([.1, 1, 10], ["0.1", "1", "10"])
                ax.minorticks_off()
                ax.tick_params(labelsize=8, pad=3)
                ax.set_axisbelow(True)
                ax.grid(color=GRID, lw=.6)
            line[0].set_ylabel(f"{direction.capitalize()} (%)")
        for t, ax in zip(deadlines, axes[0]):
            ax.set_title(f"{t:g} s", fontsize=9, weight="bold", pad=5)
        fig.text(.535, .025, "Change threshold $x$ (percentage points)", ha="center")
        fig.legend(*axes[0][0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, handlelength=2.8, fontsize=8.5, bbox_to_anchor=(.535, 1))
    return fig


def shares(x: pd.DataFrame, looks: Mapping[str, tuple[str, str]]) -> Figure:
    """Figures 10 and 11: per pool and deadline the shares of the categories, stacked. x: pool, deadline_s, category, share_percent; looks:
    category -> its label and colour (CALLS, WINNERS)."""
    pools = list(dict.fromkeys(x.pool))
    if not set(x.category) <= set(looks):
        raise ValueError(f"categories without a colour: {set(x.category) - set(looks)}")
    with plt.rc_context(PLAIN):
        fig, axes = plt.subplots(1, len(pools), figsize=(7.3, 2.45), squeeze=False)
        fig.subplots_adjust(left=.065, right=.97, top=.82, bottom=.23, wspace=.28)
        for ax, pool in zip(axes[0], pools):
            t = x.loc[x.pool == pool].pivot(index="deadline_s", columns="category", values="share_percent")
            left = pd.Series(0., index=t.index)
            for category, (label, color) in looks.items():
                width = t[category] if category in t else 0 * left
                ax.barh(range(len(t)), width, left=left, color=color, height=.71, label=label)
                left += width
            ax.set_title(pool[0].upper() + pool[1:], loc="left", pad=9, fontsize=9.5, weight="bold")
            _deadlines_down(ax, t.index)
            ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
            ax.set_xlim(0, 100)
        fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=len(looks), frameon=False, handlelength=1, columnspacing=1.3, handletextpad=.45, fontsize=8.5)
    return fig


def _deadlines_down(ax: Any, deadlines_s: Collection[float]) -> None:
    """The deadlines on the vertical axis, the shortest on top."""
    ax.set_yticks(range(len(deadlines_s)), [f"{t:g} s" for t in deadlines_s])
    ax.set_ylim(len(deadlines_s) - .5, -.5)
    ax.set_axisbelow(True)
