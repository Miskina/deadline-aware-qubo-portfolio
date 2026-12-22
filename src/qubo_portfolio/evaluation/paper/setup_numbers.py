"""The numbers of the text that count things: instances, batches, families, draws, and the tuned models."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from .numbers import APP_SETUP, INTRODUCTION, PROBLEM, RESULTS, SETUP, Number

NAMES, BATCHES = "datasets/{instances,paper}.json", "datasets/{batches,double_batches}.json"
SPLITS = ("train", "validation", "test")


@dataclass(frozen=True, eq=False)
class Setup:
    """records: the paper's instances (name, pool, n, family, split); generated: their generator metadata by instance; live: names run
    live; single, double: per split {layout: number of batches} with D and 2D jobs; ranks: the selection's table; recipes: the static
    portfolio's pattern and algorithms per layout and deadline; tuning: the performance
    build's selection.json; trees, k: of the fitted models; draws: runs per stored count; trace_end: Figure 2's last count."""
    records: pd.DataFrame
    generated: pd.DataFrame
    live: Sequence[str]
    single: Mapping[str, Mapping[str, int]]
    double: Mapping[str, Mapping[str, int]]
    ranks: pd.DataFrame
    recipes: Sequence[str]
    tuning: Mapping[str, dict]
    trees: int
    k: int
    draws: int
    trace_instance: str
    trace_end: int


def _instances(s: Setup) -> list[Number]:
    r = s.records.set_index("name")
    counts = {p: [int(((r.pool == p) & (r.split == w)).sum()) for w in SPLITS] for p in ("mqlib", "generated")}
    counts["all"] = [a + b for a, b in zip(*counts.values())]
    line = {p: " & ".join(f"{v:,}" for v in (*c, sum(c))) for p, c in counts.items()}
    maxcut, linear = r.loc[r.pool == "mqlib"], int((s.generated.field_mode != "none").sum())
    live = r.loc[list(s.live)].groupby(["pool", "split"]).size()
    return [
        Number(SETUP, "MQLib & 1,403 & 306 & 316 & 2,025", "1,403 & 306 & 316 & 2,025", line["mqlib"], "Max-Cut instances: training, validation, test, total", NAMES),
        Number(SETUP, "generated & 1,429 & 350 & 350 & 2,129", "1,429 & 350 & 350 & 2,129", line["generated"], "generated instances", NAMES),
        Number(SETUP, "together & 2,832 & 656 & 666 & 4,154", "2,832 & 656 & 666 & 4,154", line["all"], "both pools", NAMES),
        Number(SETUP, "with 50 to 1,000 vertices", "50 to 1,000", f"{maxcut.n.min():,} to {maxcut.n.max():,}", "sizes of the Max-Cut instances", NAMES),
        Number(INTRODUCTION, "instances with up to 1,000 variables", "1,000", f"{r.n.max():,}", "largest instance", NAMES),
        Number(SETUP, "The generator combines fourteen graph families", "fourteen", {14: "fourteen"}.get(n := s.generated.family.nunique(), str(n)), "families of the generated instances", "raw/instances/metadata/generated.csv"),
        Number(SETUP, "with ten distributions of coupling magnitudes", "ten", {10: "ten"}.get(n := s.generated.weight_magnitude.nunique(), str(n)), "their distributions of coupling sizes", "raw/instances/metadata/generated.csv"),
        Number(APP_SETUP, "Of the 2,129 problem instances 1,890 have linear terms", "2,129 problem instances 1,890", f"{len(s.generated):,} problem instances {linear:,}", "generated instances whose field mode is not none", "raw/instances/metadata/generated.csv"),
        Number(SETUP, "we sample 30 instances per pool", "30", str(int(live.iloc[0])) if live.nunique() == 1 else str(live.to_dict()), "live instances per pool and split", "datasets/live.json"),
        Number(SETUP, "with at least 100 variables", "100", "100" if r.loc[list(s.live)].n.min() >= 100 else str(r.loc[list(s.live)].n.min()), f"smallest live instance: n = {r.loc[list(s.live)].n.min()}", "datasets/live.json"),
        Number(INTRODUCTION, "a generated problem instance ($n=218$)", "218", str(r.n["nqa_00247"]), "Figure 1's job 1, nqa_00247", NAMES),
        Number(INTRODUCTION, "a Max-Cut problem instance ($n=706$)", "706", str(r.n["g001560"]), "Figure 1's job 2, g001560", NAMES),
        Number(PROBLEM, "one Max-Cut problem instance ($n=500$, training split)", "500", str(r.n[s.trace_instance]) if r.split[s.trace_instance] == "train" else "not in training", f"Figure 2's instance, {s.trace_instance}", NAMES)]


def _batches(s: Setup) -> list[Number]:
    one, two, v = s.single["test"], s.double["test"], s.double["validation"]
    size = {2: "cpu_gpu", 3: "cpu_gpu_strix", 4: "cpu_gpu_strix_fpga"}
    n, m, w = ([t[size[k]] for k in size] for t in (one, two, v))
    total = sum(one.values())
    return [
        Number(SETUP, "For the 666 instances in the test split this gives 333 pairs, 222 triples and 166 groups of four", "333 pairs, 222 triples and 166", f"{n[0]} pairs, {n[1]} triples and {n[2]}", "test batches by size", BATCHES),
        Number(SETUP, "This gives 1,609 layout--batch combinations per deadline", "1,609", f"{total:,}", "test batches over the six layouts", BATCHES),
        Number(SETUP, "gives 166 groups of four, 111 of six and 83 of eight", "166 groups of four, 111 of six and 83", f"{m[0]} groups of four, {m[1]} of six and {m[2]}", "test batches of 2D jobs", BATCHES),
        Number(SETUP, "or 360 combinations per deadline", "360", str(sum(two.values())), "their number over the three layouts", BATCHES),
        Number("appendix/c-results.tex", "have 164, 109 and 82 validation batches and 166, 111 and 83 test batches", "164, 109 and 82 validation batches and 166, 111 and 83", f"{w[0]}, {w[1]} and {w[2]} validation batches and {m[0]}, {m[1]} and {m[2]}", "batches of 2D jobs, both splits", BATCHES),
        Number("appendix/c-results.tex", "Validation (355 batches per deadline)", "355", str(sum(v.values())), "validation batches of 2D jobs", BATCHES)]


def _selection(s: Setup) -> list[Number]:
    best, source = s.ranks.iloc[0], "run/validation/match (= run/selection/ranks.csv, gate_selection)"
    t, tuning = s.tuning["et_q_plain"], "processed/performance_models/build/tuning/selection.json"
    chosen = t["selected"]["values"]
    return [
        Number(RESULTS, "It ranked first in 23 of the 30 combinations", "23", str(int(best.cells_first)), "cells where the chosen pair has the lowest mean validation batch loss", source),
        Number(RESULTS, r"(1.23, \cref{tab:selection})", "1.23", f"{best.mean_rank:.2f}", "its mean rank over the cells", source),
        Number(RESULTS, "among the seven candidates", "seven", {7: "seven"}.get(len(s.ranks), str(len(s.ranks))), "candidates", source),
        Number(APP_SETUP, "with every job on every device was chosen in every layout at every deadline", "every", "every" if all(r.startswith("all:") for r in s.recipes) and len(s.recipes) == 30 else str(sorted(set(s.recipes))), "static portfolio's recipes that split every device's time equally among all jobs", "evidence/baselines/test/choice.csv (= gate_static)"),
        Number(APP_SETUP, "The forest is tuned by Bayesian optimisation with 25 trials", "25", str(t["n_trials"]), "trials", tuning),
        Number(APP_SETUP, "The chosen hyperparameters are 100 trees and leaves of one for the forest", "100 trees and leaves of one", f"{s.trees} trees and leaves of {'one' if chosen['min_samples_leaf'] == 1 else chosen['min_samples_leaf']}", "trees of the stored forest; its selected smallest leaf", tuning + ", processed/models/performance/forest.npz"),
        Number(APP_SETUP, "and $k=7$ for $k$NN", "7", str(s.k), "neighbours of the stored kNN", "processed/models/performance/knn.npz"),
        Number(SETUP, "all of the 1,024 energies of the sampled solutions", "1,024", f"{s.draws:,}", "runs per stored count (Figure 2's instance)", "raw/figure_traces"),
        Number(PROBLEM, r"one call planned for 2{,}464 iterations", r"2{,}464", f"{s.trace_end:,}".replace(",", "{,}"), "last iteration of Figure 2's long calls", "raw/figure_traces")]


def numbers(s: Setup) -> list[Number]:
    return [*_instances(s), *_batches(s), *_selection(s)]
