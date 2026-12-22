"""The single-algorithm queues (paper, Sec. 5 "Baselines": every job runs one algorithm, queued over the devices that run it), as
the run did them (`pipeline.algo_queue`, models `single_<algorithm>`, policy `queue`)."""
from collections.abc import Mapping, Sequence

from ..problem import Batch, Call, Planned, Planner, Prediction, plan_of
from .greedy import SEED, instance_order
from .steps import OwnEnd, own_end_of, planned_n


def algo_queue(names: Sequence[str], device_types: Sequence[str], configuration_of: Mapping[str, str],
               seed: int = SEED) -> list[tuple[int, str, int]]:
    """Per job (device, configuration, jobs on that device): the jobs in `instance_order` go round-robin over the devices whose
    type has a configuration of the algorithm (configuration_of: device type -> configuration; `portfolio.json` `singles`)."""
    ok = [d for d, t in enumerate(device_types) if t in configuration_of]
    if not ok:
        raise ValueError("no device of the layout runs the algorithm")
    device = {p: ok[r % len(ok)] for r, p in enumerate(instance_order(names, seed))}
    count = {d: sum(v == d for v in device.values()) for d in ok}
    return [(device[p], configuration_of[device_types[device[p]]], count[device[p]]) for p in range(len(names))]


class AlgorithmQueue(Planner):
    """Every job one call of `algorithm` on its queue's device; a device with q jobs gives each B'/q, the call the longest that
    fits that share (at most the job's own profile's end under `own_length_cap`, as run: F1). Reads no prediction. Planned: value
    0 (none predicted); counts: each job's share of B' (`budgets`)."""

    def __init__(self, algorithm: str, configuration_of: Mapping[str, str], own_end: OwnEnd | None = None,
                 own_length_cap: bool = True, seed: int = SEED) -> None:
        self.algorithm, self.configuration_of = algorithm, dict(configuration_of)
        self.own_end, self.own_length_cap, self.seed = own_end, own_length_cap, seed
        self.name = f"single_{algorithm}"

    def plan(self, batch: Batch, prediction: Prediction) -> Planned:
        out, budgets = {}, {}
        for j, (d, conf, q) in enumerate(algo_queue(batch.jobs, batch.devices, self.configuration_of, self.seed)):
            job = batch.jobs[j]
            budgets[job] = batch.planning_ms / q
            n = planned_n(batch, j, batch.index[conf], budgets[job], own_end_of(self.own_end, self.own_length_cap, job, conf))
            out[job] = [Call(d, conf, n)]
        return Planned(plan_of(out), 0.0, {}, {"budgets": budgets})
