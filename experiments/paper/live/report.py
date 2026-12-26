"""The live runs' tables and conclusion from their results, stored or new.

    python -m experiments.paper.live.report results/paper_quick/live/validation results/paper_quick/live/test results/paper_quick/live/report

live.csv         the paper's table: the chosen method with the decision within the deadline, per split and deadline the live and the simulated mean
                 loss, the share of late batches and the longest delay in % of the deadline (every layout weighted the same)
means.csv        the live and simulated mean losses of every method, both days
conclusion.txt   whether live execution matches simulation"""
import argparse
from pathlib import Path

import pandas as pd

from experiments.paper.live import setup
from qubo_portfolio.evaluation import live
from qubo_portfolio.evaluation.conclusions import claims, report
from qubo_portfolio.evaluation.experiment.provenance import Reads, write_files
from qubo_portfolio.evaluation.export import METHOD_OF
from qubo_portfolio.evaluation.results import write
from qubo_portfolio.evaluation.results.validation import check_observations

BATCH = ["layout", "deadline_ms", "batch"]


def losses(b: pd.DataFrame, protocol: str) -> pd.DataFrame:
    """(policy, layout, deadline_ms, batch) x loss_live, loss_sim."""
    x = b.loc[b.protocol == protocol]
    wide = x.pivot(index=["policy", *BATCH], columns="run", values="loss").sort_index()
    return pd.DataFrame({name: wide[run] for name, run in zip(("loss_live", "loss_sim"), setup.RUNS[protocol])})


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("validation", "test", "out"):
        a.add_argument(x, type=Path)
    args = a.parse_args()
    reads, table, means, on_clock = Reads(setup.HERE), [], [], {}
    for split in setup.SPLITS:
        folder = getattr(args, split).resolve()
        b = write.read(folder)[0]
        for protocol, policies in setup.SENT.items():
            for run in setup.RUNS[protocol]:
                check_observations(b.loc[b.run == run], setup.all_batches(split), policies, f"{folder}, {run}")
            W = losses(b, protocol)
            m = W.groupby(["policy", "layout", "deadline_ms"]).mean().groupby(["policy", "deadline_ms"]).mean()
            means.append(m.reset_index().assign(split=split, protocol=protocol))
            if protocol == "on_clock":
                on_clock[split], mean = W.xs(setup.CHOSEN, level="policy"), m.xs(setup.CHOSEN, level="policy")
        e = write.read_extra(folder)
        late = live.lateness(e.loc[e.protocol == "on_clock"].rename(columns={"deadline_ms": "budget_ms"}))
        table.append(mean.join(late.rename_axis("deadline_ms").rename(columns={"share": "late_percent", "longest": "longest_delay_percent"}))
                     .reset_index().assign(split=split))
    x = pd.concat(means, ignore_index=True)
    x["method"] = x.policy.map(METHOD_OF)
    write_files(args.out, {"live.csv": pd.concat(table)[["split", "deadline_ms", "loss_live", "loss_sim", "late_percent", "longest_delay_percent"]].to_csv(index=False, float_format="%.17g"),
                           "means.csv": x[["split", "protocol", "method", "deadline_ms", "loss_live", "loss_sim"]].to_csv(index=False, float_format="%.17g"),
                           "conclusion.txt": report.text([claims.live_agreement(on_clock)])}, reads.record())


if __name__ == "__main__":
    main()
