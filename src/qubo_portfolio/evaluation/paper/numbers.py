"""One number printed in the paper's text and what we get for it. The lists are in `simulated_numbers.py` (test and validation
batch losses), `measured_numbers.py` (live runs, decision times, device check) and `setup_numbers.py` (instances, batches, models)."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

RESULTS, SETUP, PROBLEM = "sections/06-results.tex", "sections/05-setup.tex", "sections/03-problem-setting.tex"
ABSTRACT, INTRODUCTION, DISCUSSION, CONCLUSION = ("sections/00-abstract.tex", "sections/01-introduction.tex", "sections/07-discussion.tex",
                                                  "sections/08-conclusion.tex")
APP_SETUP, APP_RESULTS = "appendix/b-setup.tex", "appendix/c-results.tex"


@dataclass(frozen=True)
class Number:
    """printed: the number as the paper's source has it; quote: the words around it in `file` (they contain it); ours: the same
    number from the stored results, written the same way; how: what it is; source: the files it comes from."""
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
    """The list as a markdown table."""
    def cell(x: str) -> str:
        return x.replace("|", r"\|")
    rows = [f"| {i} | `{n.file}` | {cell(n.quote)} | `{cell(n.printed)}` | `{cell(n.ours)}` | {'yes' if n.equal else '**no**'} | {cell(n.how)} | {cell(n.source)} |"
            for i, n in enumerate(numbers, 1)]
    return "\n".join(["| | file | where it stands | printed | ours | equal | what it is | from |", "|---|---|---|---|---|---|---|---|", *rows]) + "\n"
