"""Where the problem instances come from (paper, App. B), from their names and the metadata of the two pools: MQLib's Max-Cut
instances by the origin their comment names, generated ones by coupling family."""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from .style import RULE, row, section, tabular

SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class Source:
    """A group of MQLib instances: its name, how its instances were obtained, and the pattern of their comments."""
    name: str
    how: str
    pattern: str


SOURCES = (  # the first that matches
    Source("G-set", "rudy generator, Helmberg and Rendl (2000)", r"helmberg and rendl"),
    Source("OR-Library BQP", "Beasley instances (OR-Library)", r"Beasley|bqp"),
    Source("Biq Mac library", "Max-Cut and QUBO test set of Biq Mac", r"biqmac"),
    Source("Spin glass, torus", r"toroidal spin glasses (Festa et al.\ 2002)", r"festa"),
    Source("Steiner tree graphs", "SteinLib and DIMACS 11 Steiner tree graphs", r"Steiner|STP File|SteinLib|PCST|Indaco Biazzo"),
    Source("Random graphs", "MQLib's random graph generators", r"rudy library in python|Graph parameters"),
    Source("Graph colouring", "DIMACS colouring graphs", r"coloring"),
    Source("TSPLIB", "TSPLIB graphs", r"TSPLIB|\btsp\b"),
    Source("Graph isomorphism", "isomorphism-testing graphs", r"isomorphism"),
    Source("Image segmentation", "Berkeley segmentation images", r"Image segmentation"),
    Source("other", "other MQLib collections (tori, independent-set graphs, networks)", ""))
KINDS = {"nongraphon": "network model", "graphon": "random graphon, density calibrated"}   # in the table's order
FAMILIES = {"ba": r"Barab\'asi--Albert", "complete": "complete", "regular": "random regular", "rgg": "random geometric",
            "ws": "Watts--Strogatz", "banded": "banded", "er": r"Erd\H{o}s--R\'enyi", "latent_logistic": "latent logistic",
            "nested": "nested", "rank1": "rank one", "sbm2_assort": "SBM, 2 blocks, assortative",
            "sbm2_disassort": "SBM, 2 blocks, disassortative", "sbm4_assort": "SBM, 4 blocks, assortative",
            "sbm4_disassort": "SBM, 4 blocks, disassortative"}


def source_of(comment: str) -> Source:
    return next(s for s in SOURCES if re.search(s.pattern, comment, re.IGNORECASE))


def _line(name: str, how: str, x: pd.DataFrame) -> str:
    low, high = int(x.n.min()), int(x.n.max())
    counts = [int((x.split == s).sum()) for s in SPLITS]
    return row([name, how, str(low) if low == high else f"{low}--{high}", *(f"{c:,}" for c in counts)])


def table(names: Mapping[str, Sequence[str]], mqlib: pd.DataFrame, generated: pd.DataFrame) -> str:
    """names: per split its instances; mqlib, generated: the pools' metadata by instance (mqlib: comments, n; generated: family,
    family_kind, n, weight_magnitude, sign_mode, field_mode)."""
    split = pd.Series({n: s for s in SPLITS for n in names[s]}, name="split")
    if len(split) != sum(map(len, names.values())):
        raise ValueError("a name in two splits")
    M, G = mqlib.join(split, how="inner"), generated.join(split, how="inner")
    if len(M) + len(G) != len(split):
        raise ValueError("a name in both pools or in neither")
    found = M.comments.map(lambda c: source_of(str(c)).name)
    rows = [section("MQLib Max-Cut collection, selected", 6),
            *(_line(s.name, s.how, M.loc[found == s.name]) for s in SOURCES if (found == s.name).any()),
            _line(r"\emph{all MQLib}", "", M), RULE,
            section(r"generated: coupling family $\times$ weight magnitude $\times$ sign $\times$ linear terms", 6)]
    for kind, how in KINDS.items():
        rows += [_line(FAMILIES[str(f)], how, g) for f, g in G.loc[G.family_kind == kind].groupby("family")]
    rows += [_line(r"\emph{all generated}", f"{G.weight_magnitude.nunique()} magnitudes, {G.sign_mode.nunique()} sign modes, {G.field_mode.nunique()} field modes", G),
             RULE, _line(r"\emph{all}", "", pd.concat([M, G]))]
    return tabular(r"l>{\raggedright\arraybackslash}p{5.4cm}rrrr", [r"source & how obtained & $n$ & train & valid. & test \\"], rows)
