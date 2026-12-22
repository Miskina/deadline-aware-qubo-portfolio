"""What the three gates of the paper's tables, figures and numbers share (design note 26): the instances' references, the simulated
losses (evaluation.paper.inputs) and a tally that keeps every difference."""
import common

from qubo_portfolio import paths
from qubo_portfolio.data import datasets
from qubo_portfolio.evaluation.paper import inputs


class Tally:
    """Counts of equal items per check, and the first differences of each."""

    def __init__(self, shown=5):
        self.n, self.differences, self.notes, self.shown = {}, {}, [], shown

    def check(self, what, mine, theirs, where=""):
        self.n[what] = self.n.get(what, 0) + 1
        if mine != theirs:
            self.differences.setdefault(what, []).append(f"{where}: ours {mine!r}, stored {theirs!r}")

    def lines(self, what, mine, theirs):
        for i in range(max(len(mine), len(theirs))):
            a, b = (x[i] if i < len(x) else None for x in (mine, theirs))
            self.check(what, a, b, f"line {i + 1}")

    def close(self, name):
        """Prints the counts; True if everything is equal and something was compared."""
        for what, n in self.n.items():
            bad = self.differences.get(what, [])
            print(f"  {what:74s} {n - len(bad):>6d} / {n:<6d}")
            for d in bad[:self.shown]:
                print(f"      {d}")
        for note in self.notes:
            print(f"  note: {note}")
        ok = bool(self.n) and not self.differences
        print(f"GATE {name} {'PASS' if ok else 'FAIL'}")
        return ok


class Names:
    """A split's instances and their pools, enough for common.references."""

    def __init__(self, split):
        master = datasets.instances()
        self.names = (paths.RUN / split / "instances.txt").read_text().split()
        self.pool = {n: master[n]["pool"] for n in self.names}


def pools():
    return {n: r["pool"] for n, r in datasets.instances().items()}


def references():
    return {s: common.references(Names(s)) for s in common.SPLITS}


def simulated():
    r = references()
    return inputs.read(r["test"], r["validation"])


def printed(name):
    """A table file of the paper without its leading comment lines."""
    lines = (paths.PAPER_TABLES / f"{name}.tex").read_text().splitlines()
    while lines and lines[0].startswith("%"):
        lines.pop(0)
    return lines
