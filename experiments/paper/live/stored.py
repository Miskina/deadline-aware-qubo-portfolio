"""The paper's stored readings of the live runs in the common tables.

    python -m experiments.paper.live.stored results/stored/live/validation"""
import argparse
import json
from pathlib import Path

import pandas as pd

from experiments.paper.live import setup
from qubo_portfolio import paths
from qubo_portfolio.data.tables import read_exact
from qubo_portfolio.evaluation.experiment.provenance import Reads
from qubo_portfolio.evaluation.results import run as stored_run
from qubo_portfolio.evaluation.results import write
from qubo_portfolio.evaluation.results.tables import RESULT, Manifest


def clocks(protocol: str, split: str) -> pd.DataFrame:
    """Start, end and delay of every batch, and its launched calls without draws, as the run's own scoring wrote them."""
    out = []
    for plan in sorted((paths.RAW / "live" / stored_run.LIVE[protocol] / split).glob("*/plan.json")):
        source = json.loads(plan.read_text())["source"]
        b, c = read_exact(plan.parent / "score_batches.csv"), read_exact(plan.parent / "score_calls.csv")
        key = b.batch.str.split("|", expand=True)
        unread = (c.read == 0).groupby(c.batch).sum()
        out.append(pd.DataFrame(dict(study=setup.STUDY, protocol=protocol, split=split, workload=1, layout=key[0], deadline_ms=key[1].astype(int), batch=key[2].astype(int),
                                     run=setup.RUNS[protocol][0], policy=setup.POLICY[f"{source['model']} x {source['policy']}"], start_ms=b.start_ms, end_ms=b.end_ms,
                                     late_ms=b.late_ms, unread=b.batch.map(unread))))
    return pd.concat(out, ignore_index=True)[[*RESULT, "start_ms", "end_ms", "late_ms", "unread"]]


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("out", type=Path)
    a.add_argument("--workers", type=int, default=1, help="not used")
    args = a.parse_args()
    out = args.out.resolve()
    reads, split = Reads(setup.HERE), out.name
    tables = [stored_run.read_live(split, protocol) for protocol in setup.SENT]
    b, j = (pd.concat([t[k] for t in tables], ignore_index=True) for k in (0, 1))
    extra = pd.concat([clocks(p, split) for p in setup.SENT], ignore_index=True)
    made = reads.record()
    write.write(out, b, j, Manifest("stored", setup.STUDY, "live", made["inputs"], {}, ["position (file order)"], sorted(set(b.policy)),
                                    len(b[["protocol", "layout", "deadline_ms", "batch"]].drop_duplicates()), {}, "the readings stored with the paper", made=made), extra)


if __name__ == "__main__":
    main()
