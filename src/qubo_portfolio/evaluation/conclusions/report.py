"""The conclusions as text and as rows."""
from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from ..statistics.inference import holm
from .claims import Comparison, Conclusion
from .tests import ALPHA


def _verdict(ok: bool, yes: str, no: str) -> str:
    return yes if ok else no


def _at_deadlines(c: Comparison) -> str:
    """What the claimed deadlines say, e.g. "supported at 5 s; unclear at 0.5, 1, 2, 3 s"."""
    verdicts = c.verdicts()
    v = {B: verdicts[B] for B in c.claimed}
    if set(v.values()) == {"supports"} and len(v) == len(c.table):
        return "supported at every deadline"
    named = {"supports": "supported", "unclear": "unclear", "against": "against"}
    at = {word: ", ".join(f"{B / 1000:g}" for B, found in v.items() if found == verdict) for verdict, word in named.items()}
    return "; ".join(f"{word} at {deadlines} s" for word, deadlines in at.items() if deadlines)


def _comparison(c: Comparison) -> list[str]:
    verdicts = c.verdicts()
    out = [f"  [{_at_deadlines(c)}] {c.text}"]
    for B, r in c.table.iterrows():
        note = "" if B in c.claimed else "   (not counted)"
        out.append(f"      {int(str(B)) / 1000:>3g} s  {r['mean']:+.4f}  [{r.low:+.4f}, {r.high:+.4f}]   p {'< 0.0001' if r.p < 1e-4 else f'= {r.p:.4f}'}  {verdicts[int(str(B))]}{note}")
    return out


SYMBOL = {"supports": "✓", "against": "✗", "unclear": "–"}


def _surviving(c: Conclusion) -> tuple[int, int]:
    """Of the claimed results that support the conclusion: how many still do with Holm over all its claimed tests together."""
    claimed = pd.concat([x.table.loc[list(x.claimed)] for x in c.comparisons])
    together = holm(claimed.p_alone.to_list(), ALPHA)[1]
    return int((together & claimed.passes.to_numpy(bool)).sum()), int(claimed.passes.sum())


def summary(conclusions: Iterable[Conclusion]) -> str:
    """One row per hypothesis, one column per deadline."""
    out = ["✓ supports the conclusion, ✗ speaks against it (exploratory: a second test, in the other direction), – unclear; in brackets: a deadline left out of the count"]
    for c in conclusions:
        deadlines = list(c.comparisons[0].table.index)
        wide = max(len(x.text) for x in (*c.comparisons, *c.indications))
        found = [v for x in c.comparisons for B, v in x.verdicts().items() if B in x.claimed]
        out += ["", c.title, f"{'':{wide}s}" + "".join(f"{f'{B / 1000:g} s':>7s}" for B in deadlines)]
        for i, x in enumerate((*c.comparisons, *c.indications)):
            if i == len(c.comparisons):
                out.append("an indication only, not counted:")
            v = x.verdicts()
            out.append(f"{x.text:{wide}s}" + "".join(f"{SYMBOL[v[B]] if B in x.claimed else f'({SYMBOL[v[B]]})':>7s}" for B in deadlines))
        out += [f"counted: {', '.join(f'{found.count(v)} {SYMBOL[v]}' for v in SYMBOL)}; with Holm over all of them together "
                f"{' of '.join(map(str, _surviving(c)))} ✓ stay",
                f"the paper's statements: {sum(s.holds for s in c.statements)} of {len(c.statements)} hold"]
        out += [f"caveat: {c.caveat}"] * bool(c.caveat)
    return "\n".join(out) + "\n"


def text(conclusions: Iterable[Conclusion]) -> str:
    conclusions = list(conclusions)
    out = [summary(conclusions), "Details", ""]
    for c in conclusions:
        out += [c.title, " As written"] + [f"  [{_verdict(s.holds, 'holds', 'DOES NOT HOLD')}] {s.text}: {s.found}" for s in c.statements]
        out += [" Tested (mean, 95 % interval, largest adjusted p of the seeds)"] + [line for x in (*c.comparisons, *c.indications) for line in _comparison(x)]
        for title, t in c.tables.items():
            out += [f" {title}", t.rename(columns=lambda B: f"{B / 1000:g} s").rename_axis(columns=None).to_string()]
        out.append("")
    return "\n".join(out)


def rows(conclusions: Iterable[Conclusion]) -> pd.DataFrame:
    """One row per comparison and deadline."""
    return pd.concat([x.table.reset_index().assign(conclusion=c.title, comparison=x.text, verdict=list(x.verdicts().values()), claimed=lambda t, x=x: t.deadline_ms.isin(x.claimed))
                      for c in conclusions for x in (*c.comparisons, *c.indications)], ignore_index=True)
