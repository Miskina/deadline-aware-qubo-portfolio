"""A LaTeX table of the paper as plain text in columns: the same cells, for reading in a terminal. Bold cells have a star."""
from __future__ import annotations

import re

Cell = tuple[int, str]   # columns it spans, text
SYMBOLS = {r"^\dagger": "+", r"\mathbb E": " E", r"\max": "max", r"\times": " x", r"\Dhat": "D-hat", r"\Dact": "D", r"\scale_{\Prob}": "C_Q", r"\Jobs": "jobs", r"\Devs": "devices",
           r"\'o": "ó", r"\'a": "á", r"\'e": "é", r"\H{o}": "ő", "{,}": ",", r"\%": "%", r"\ ": " ", "~": " ", "---": "-", "--": "-"}
GAP = "  "


def plain(cell: str) -> str:
    """A cell's text without LaTeX."""
    for old, new in SYMBOLS.items():
        cell = cell.replace(old, new)
    cell = re.sub(r"\\textbf\{([^{}]*)\}", r"\1 *", cell)
    cell = re.sub(r"\\(emph|texttt)\{([^{}]*)\}", r"\2", cell)
    return re.sub(r"\s+", " ", re.sub(r"[${}]", "", cell)).strip()


def _cells(line: str) -> list[Cell]:
    out = []
    for x in re.split(r"(?<!\\)&", line.strip().removesuffix(r"\\")):
        several = re.fullmatch(r"\s*\\multicolumn\{(\d+)\}\{[^{}]*\}\{(.*)\}\s*", x)
        out.append((int(several[1]), plain(several[2])) if several else (1, plain(x)))
    return out


def _widths(rows: list[list[Cell]], columns: int) -> list[int]:
    width = [0] * columns
    for spanning in (False, True):   # a cell over several columns widens the last of them where they are too narrow for it
        for r in rows:
            at = 0
            for n, text in r:
                if (n > 1) == spanning and n < columns:
                    width[at + n - 1] += max(0, len(text) - sum(width[at:at + n]) - len(GAP) * (n - 1))
                at += n
    return width


def _line(cells: list[Cell], width: list[int]) -> str:
    at, parts = 0, []
    for n, text in cells:
        room = sum(width[at:at + n]) + len(GAP) * (n - 1)
        parts.append(text.ljust(room) if at == 0 else text.center(room) if n > 1 else text.rjust(room))
        at += n
    return GAP.join(parts).rstrip()


def as_text(table: str) -> str:
    """One tabular as `style.tabular` writes it."""
    lines = [x for x in table.splitlines() if x.strip() and not x.startswith(("%", r"\begin", r"\end", r"\toprule", r"\bottomrule", r"\cmidrule"))]
    rows = [None if x.startswith(r"\midrule") else _cells(x) for x in lines]
    filled = [r for r in rows if r is not None]
    columns = max(sum(n for n, _ in r) for r in filled)
    width = _widths(filled, columns)
    rule = "-" * (sum(width) + len(GAP) * (columns - 1))
    return "\n".join([rule if r is None else _line(r, width) for r in rows]) + "\n"
