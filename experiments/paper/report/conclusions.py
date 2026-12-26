"""The paper's conclusions, each tested on the results of the experiments: a summary, then every statement and test with its numbers.

    python -m experiments.paper.report.conclusions results/paper_quick

writes conclusions.txt, conclusions.csv (every test at every deadline) and conclusions.manifest.json into results/paper_quick/paper, or into the
folder of --out."""
from experiments.paper.report import sources, write
from qubo_portfolio.evaluation.conclusions import from_results, report
from qubo_portfolio.evaluation.experiment.provenance import Reads
from qubo_portfolio.evaluation.paper import inputs


def main() -> None:
    args = sources.arguments(__doc__)
    reads = Reads(sources.HERE)
    found = from_results.conclusions(inputs.read(args.results), args.workers)
    write.in_report(args.out, "conclusions", {"conclusions.txt": report.text(found), "conclusions.csv": write.csv(report.rows(found))}, reads.record())
    print(report.summary(found))


if __name__ == "__main__":
    main()
