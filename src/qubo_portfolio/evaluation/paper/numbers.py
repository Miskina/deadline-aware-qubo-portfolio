"""One number printed in the paper's text and what we get for it. The lists are in `simulated_numbers.py` (test and validation
batch losses), `measured_numbers.py` (live runs, decision times, device check) and `setup_numbers.py` (instances, batches, models)."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import pandas as pd

RESULTS, SETUP, PROBLEM = "sections/06-results.tex", "sections/05-setup.tex", "sections/03-problem-setting.tex"
ABSTRACT, INTRODUCTION, DISCUSSION, CONCLUSION = ("sections/00-abstract.tex", "sections/01-introduction.tex", "sections/07-discussion.tex",
                                                  "sections/08-conclusion.tex")
FROM_STORED = "from the paper's stored study: "   # sources that are results of the paper, not measurements
APP_SETUP, APP_RESULTS = "appendix/b-setup.tex", "appendix/c-results.tex"


@dataclass(frozen=True)
class Number:
    """printed: the number as the paper's source has it; quote: the words around it in `file` (they contain it); ours: the same
    number from the results, written the same way; how: what it is; source: the files it comes from (main, double_load, oracle and live
    are in the results folder, run, raw, processed and studies in data/)."""
    file: str
    quote: str
    printed: str
    ours: str
    how: str
    source: str

    def __post_init__(self) -> None:
        if self.printed not in self.quote:
            raise ValueError(f"{self.printed!r} is not in its quote {self.quote!r}")

    @property
    def equal(self) -> bool:
        return self.printed == self.ours


def span(values: Iterable[float], digits: int = 0, dash: str = "--") -> str:
    """The smallest and largest value, "41--54"."""
    v = list(values)
    return f"{min(v):.{digits}f}{dash}{max(v):.{digits}f}"


def listed(numbers: Sequence[Number]) -> str:
    """The list as text: where a number stands, whether ours is the printed one, what it is and what it was made from."""
    out = [f"{sum(n.equal for n in numbers)} of the {len(numbers)} numbers in the paper's text are the same here", ""]
    for i, n in enumerate(numbers, 1):
        found = f"{n.ours}   as printed" if n.equal else f"{n.ours}   DIFFERS: the paper has {n.printed}"
        out += [f"{i}. {n.file}: \"{n.quote}\"", f"     {found}", f"     {n.how}", f"     [{n.source}]"]
    return "\n".join(out) + "\n"


def rows(numbers: Sequence[Number]) -> pd.DataFrame:
    """The same as a table, one row per number."""
    return pd.DataFrame([(n.file, n.quote, n.printed, n.ours, n.equal, n.how, n.source) for n in numbers],
                        columns=pd.Index(["file", "quote", "printed", "here", "same", "what", "source"]))
