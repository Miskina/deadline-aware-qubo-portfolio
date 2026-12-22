"""The decision time D-hat and the devices' time B' = B - D-hat (paper, Sec. 4.1): measured inputs of the run, not a model.

D-hat = the measured median planning time of the (layout, predictor, policy) + the slowest feature extraction of the batch.
"""
from pathlib import Path

from ..data.tables import read_exact


class DecisionTimes:
    """The measured decision times of a run: per (layout, predictor, policy) the median planning time without features
    (overhead_plan.csv, total_ms), per (split, batch size, batch) the slowest feature extraction of the batch (batch_features.csv,
    features_max_ms). Predictor and split names are the run's own (e.g. et_q_plain, valid)."""

    def __init__(self, run: Path | str) -> None:
        op = read_exact(Path(run) / "overhead_plan.csv")
        bf = read_exact(Path(run) / "batch_features.csv")
        self.planning = {(str(layout), str(model), str(policy)): float(ms)
                         for layout, model, policy, ms in zip(op.layout, op.model, op.policy, op.total_ms)}
        self.features = {(str(split), int(k), int(batch)): float(ms)
                         for split, k, batch, ms in zip(bf.split, bf.k, bf.batch, bf.features_max_ms)}

    def decision_ms(self, layout: str, model: str, policy: str, split: str, k: int, batch: int) -> float:
        """D-hat = planning time + the batch's slowest feature extraction."""
        return self.planning[(layout, model, policy)] + self.features[(split, k, batch)]

    def planning_ms(self, B: float, layout: str, model: str, policy: str, split: str, k: int, batch: int) -> float:
        """B' = B - planning time - slowest feature extraction (subtracted in this order, as the run did)."""
        return float(B) - self.planning[(layout, model, policy)] - self.features[(split, k, batch)]
