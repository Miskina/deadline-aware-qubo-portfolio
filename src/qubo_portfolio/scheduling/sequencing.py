"""Sequencers turn a plan (what) into a schedule (when). The paper's rule is LaunchOrder (App. B, "Launch order")."""
from .problem import Batch, Plan, Schedule, Sequencer, calls

CLOCK_TIE = 1e-9   # devices whose clocks differ by at most this become free together


class LaunchOrder(Sequencer):
    """App. B: every device keeps a clock that starts at D-hat. Repeatedly, the device that becomes free earliest takes, among the
    calls still left on the devices free at that moment, the call whose job has the fewest calls already placed, then the shortest
    (planned time, with margins), then the one with the lower job and device index. The clocks advance by planned times.

    The last tie, between two calls of one job on one device with equal planned time, goes to the call listed first; a job's calls
    are listed in the canonical order of `problem.calls`."""

    def schedule(self, plan: Plan, batch: Batch) -> Schedule:
        left = {}
        for j, job in enumerate(batch.jobs):
            for position, call in enumerate(calls(plan, job)):
                left.setdefault(call.device, []).append((batch.planned_ms(j, call), j, position, call))
        clock = {d: float(batch.decision_ms) for d in left}
        placed, out = {}, {d: [] for d in range(len(batch.devices))}
        while any(left.values()):
            free_at = min(clock[d] for d in left if left[d])
            best = None
            for d in sorted(d for d in left if left[d] and clock[d] <= free_at + CLOCK_TIE):
                for x in left[d]:
                    t, j, position, _ = x
                    key = (placed.get(j, 0), t, j, d, position)
                    if best is None or key < best[0]:
                        best = (key, d, x)
            assert best is not None
            _, d, x = best
            left[d].remove(x)
            placed[x[1]] = placed.get(x[1], 0) + 1
            out[d].append((batch.jobs[x[1]], x[3]))
            clock[d] += x[0]
        return Schedule(batch.decision_ms, tuple(tuple(out[d]) for d in range(len(batch.devices))))
