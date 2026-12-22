"""Grid samplers (design note 5): the runs of one algorithm on one instance at a given iteration count, on one device.

    sample(N, runs) -> (runs,) float64 final QUBO energies in run order; N = 0: the start states

Every sampler runs 1,024 runs per call and refuses any other number. The settings are the parent's for the master
(`solver_spec.py`): every count is a fresh call with the same seed, so the runs of different counts share their random streams.

- SASampler: the C++ annealer of external/qubo-solvers on this machine's CPU (8 threads; a run's law and its bits do not depend
  on the thread count): CSR, float32, byte states, T_start = max(max_i sum_j |Q_ij|, max_i |h_i|) / ln 2 (at least 1e-8) down to
  1e-8 geometrically over the N sweeps, master seed `seed`, runs from 0. N = 0: the first row of a recorded 1-sweep call.
- SBSampler: simulated bifurcation (bSB, dSB) with torch on CUDA, the step of beef_torch.py written out here; time step bSB 0.5,
  dSB 0.1; pump linspace(1e-12, 1, N); c0 = 0.5 / (J_rms sqrt(n)); momenta U(-0.1, 0.1) from torch.manual_seed(seed) set before
  every call; sparse CSR coupling at density <= 0.5, dense above. N = 0: the all-ones assignment (positions 0, read as spin +1).
- TabuRunsSampler: tabu's stored long runs (data/raw/tabu_runs): a call of N moves is the long run's row at checkpoint N; any
  other N is refused.
Not here yet: dSB on the U50 FPGA (fpga/ host library, under the thermal guard); future work.
"""
import json
import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import scipy.sparse as sp

from .. import paths
from ..data import instances

RUNS = 1024
TABU_RUN_FILE = "{pool}/{instance}.npy"   # under paths.TABU_RUNS


def _check_runs(runs):
    if runs != RUNS:
        raise ValueError(f"this sampler runs {RUNS} runs per call, not {runs}")


class SASampler:
    name = "sa"
    T_END = 1e-8
    T_FLOOR = 1e-8

    def __init__(self, threads=8):
        self.threads = int(threads)

    def prepare(self, instance, seed):
        Q, h = instances.matrix(instance.pool, instance.name)
        self.Q = cast(sp.csr_array, sp.csr_array(Q).astype(np.float32))
        self.Q.sort_indices()
        self.h = np.asarray(h).astype(np.float32)
        abs_rows = np.asarray(abs(self.Q).sum(axis=1)).ravel()
        largest = max(float(abs_rows.max()) if abs_rows.size else 0.0, float(np.abs(self.h).max()))
        self.T_start = max(largest / math.log(2), self.T_FLOOR)
        self.options: dict[str, Any] = dict(num_runs=RUNS, master_seed=int(seed), run_start=0, T_start=float(self.T_start), T_end=self.T_END,
                            threads=self.threads, precision="float32", state_storage="byte")

    def sample(self, N, runs):
        from qubo_solvers.annealer import anneal
        _check_runs(runs)
        if N == 0:   # the annealer refuses 0 sweeps; the first row of a recorded call holds the start states
            recorded = anneal(self.Q, self.h, num_sweeps=1, record=True, **self.options).energies
            assert recorded is not None
            return np.asarray(recorded[0], np.float64)
        return np.asarray(anneal(self.Q, self.h, num_sweeps=int(N), **self.options).final_energies, np.float64)

    def settings(self):
        from qubo_solvers.annealer import build_info
        return dict(device="cpu", build_info=build_info(), matrix="csr", **self.options)


class SBSampler:
    DT = {"bsb": 0.5, "dsb": 0.1}
    SPARSE_UP_TO = 0.5       # density at or below it: sparse CSR coupling
    PUMP = (1e-12, 1.0)

    def __init__(self, algorithm, device="cuda"):
        if algorithm not in self.DT:
            raise ValueError(f"no SB algorithm {algorithm!r}")
        self.name, self.dt, self.device = algorithm, self.DT[algorithm], device

    def prepare(self, instance, seed):
        """The Ising pair the parent's loader gives (benchmark_beef.load_ising_instance): E_QUBO(x) = s^T J s + h^T s - sum J + sum h
        with s = 2x - 1; a Max-Cut graph has J = w / 2 on both halves and h = 0, a generated QUBO J = Q / 4, h = (h + rowsum Q) / 2."""
        import torch
        Q, h = instances.matrix(instance.pool, instance.name)
        if instance.pool == "mqlib":
            J = (sp.csr_array(Q).toarray() / 4.0).astype(np.float32)
            hi = np.zeros(J.shape[0], np.float32)
        else:
            Q = sp.csr_array(Q).astype(np.float64)
            J = (Q.toarray() / 4.0).astype(np.float32)
            hi = ((np.asarray(h, np.float64) + np.asarray(Q.sum(axis=1)).ravel()) / 2.0).astype(np.float32)
        self.n = J.shape[0]
        dev = torch.device(self.device)
        self.J = torch.from_numpy(J).to(device=dev).requires_grad_(False)
        self.h = torch.from_numpy(hi).to(device=dev, dtype=self.J.dtype).requires_grad_(False)
        self.offset = -self.J.sum() + self.h.sum()
        rms = torch.sqrt((torch.sum(self.J ** 2) + torch.sum((self.h / 2) ** 2)) / (self.n * (self.n - 1)))
        self.c0 = 0.5 / (rms * math.sqrt(self.n))
        self.sparse = instance.density <= self.SPARSE_UP_TO
        self.coupling = self.J.to_sparse_csr() if self.sparse else self.J
        self.seed = int(seed)

    def _energy(self, spins):
        import torch
        s = torch.sign(spins)
        E = torch.sum(s * (self.J @ s), dim=0) + torch.sum(self.h.reshape(self.n, 1) * s, dim=0) + self.offset
        return E.detach().cpu().numpy().astype(np.float64)

    def _positions(self, N, runs):
        """N steps of bSB (force on the positions) or dSB (force on their signs); walls at |x| = 1 (x <- sign x, p <- 0)."""
        import torch
        J, dt, c0 = self.coupling, self.dt, self.c0
        force = torch.sparse.addmm if self.sparse else torch.addmm
        hf = self.h.reshape(self.n, 1) / 2
        p = torch.rand((self.n, runs), device=self.J.device, requires_grad=False, dtype=self.J.dtype) * 0.2 - 0.1
        x = torch.zeros((self.n, runs), device=self.J.device, requires_grad=False, dtype=self.J.dtype)
        pump = np.linspace(*self.PUMP, int(N))
        for k in range(int(N)):
            alpha = pump[k]
            grad = force(hf, J, torch.sign(x) if self.name == "dsb" else x)
            p += dt * (-(1 - alpha) * x - c0 * grad)
            x += dt * p
            wall = torch.abs(x) >= 1
            x = torch.where(wall, torch.sign(x), x)
            p[wall] = 0.0
        return x

    def sample(self, N, runs):
        import torch
        _check_runs(runs)
        if N == 0:
            return self._energy(torch.ones((self.n, runs), dtype=self.J.dtype, device=self.J.device))
        torch.manual_seed(self.seed)
        x = self._positions(N, runs)
        return self._energy((x >= 0).to(torch.uint8).to(dtype=self.J.dtype) * 2 - 1)

    def settings(self):
        return dict(device=self.device, dt=self.dt, sparse=bool(self.sparse), seed=self.seed, pump=list(self.PUMP))


class TabuRunsSampler:
    """Tabu from its stored long run: the row at checkpoint N is what a call of N moves returns (seed 0 only)."""
    name = "tabu"

    def __init__(self, data: Path = paths.DATA) -> None:
        self.data = Path(data)

    def prepare(self, instance, seed):
        rows = paths.within(self.data, paths.TABU_RUNS) / TABU_RUN_FILE.format(pool=instance.pool, instance=instance.name)
        info = json.loads(rows.with_suffix(".json").read_text())
        if int(seed) != int(info["config"]["seed"]):
            raise ValueError(f"{instance.name}: the stored long run has seed {info['config']['seed']}, not {seed}")
        self.checkpoints = np.asarray(info["checkpoints"], np.int64)
        self.rows = np.load(rows, mmap_mode="r")
        self.index = {int(c): i for i, c in enumerate(self.checkpoints)}
        self.info = dict(config=info["config"], qubo_solvers_source=info.get("qubo_solvers_source"))

    def sample(self, N, runs):
        _check_runs(runs)
        if int(N) not in self.index:
            raise KeyError(f"{N} moves is not a checkpoint of the long run")
        return np.asarray(self.rows[self.index[int(N)]], np.float64)

    def settings(self):
        return dict(device="stored long run", **self.info)
