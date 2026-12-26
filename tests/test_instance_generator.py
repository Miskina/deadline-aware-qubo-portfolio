"""The generator of the paper's instances: the design, and small instances built from constructed settings."""
import dataclasses
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import numpy as np

from qubo_portfolio import paths
from qubo_portfolio.data import instances
from qubo_portfolio.instances import connectivity, couplings, linear_terms
from qubo_portfolio.instances.design import Settings, design
from qubo_portfolio.instances.generate import build, generate


def settings(family="er", level=0.5, n=30, magnitude="gauss", sign="neg0.5", field="iid1", seed=1) -> Settings:
    return Settings("x", "A", family, "graphon" if family in connectivity.SHAPES else "nongraphon", level, n, magnitude, sign, field, seed)


class Design(unittest.TestCase):
    def setUp(self):
        self.rows = design()

    def test_every_cell_is_balanced(self):
        self.assertEqual((len(self.rows), len({r.instance_id for r in self.rows}), len({r.instance_seed for r in self.rows})), (2129,) * 3)
        cells = Counter((r.family, r.level) for r in self.rows)
        self.assertEqual((cells["er", 0.05], cells["ws", 16.0], cells["complete", 1.0]), (17, 38, 150))
        signs = Counter(r.sign_mode for r in self.rows if r.family == "complete")      # 150 of 4 x 38 in random order
        self.assertEqual((max(signs.values()), min(signs.values()) >= 36), (38, True))
        self.assertEqual(set(signs), set(couplings.SIGNS))

    def test_sizes(self):
        self.assertTrue(all(64 <= r.n_nodes <= 1000 for r in self.rows))
        self.assertGreaterEqual(min(r.n_nodes for r in self.rows if r.family == "er" and r.level == 0.005), connectivity.smallest_n(0.005))

    def test_it_is_the_same_every_time(self):
        self.assertEqual(self.rows, design())


class Build(unittest.TestCase):
    def test_every_kind_gives_a_symmetric_problem_without_diagonal(self):
        kinds = [settings(f) for f in connectivity.SHAPES] + [settings(f, levels[-1]) for f, levels in connectivity.FAMILIES.items()]
        kinds += [settings(magnitude=m) for m in couplings.MAGNITUDES] + [settings(sign=s) for s in couplings.SIGNS] + [settings(field=f) for f in linear_terms.MODES]
        for s in kinds:
            Q, h, facts = build(s)
            self.assertEqual((Q.shape, h.shape), ((30, 30), (30,)), s)
            self.assertEqual(abs(Q - Q.T).nnz, 0, s)
            self.assertFalse(Q.diagonal().any(), s)
            self.assertEqual(facts["n_edges"], Q.nnz / 2, s)
            self.assertEqual(h.any(), s.field_mode != "none", s)

    def test_the_seed_decides(self):
        same, other = settings(), settings(seed=2)
        self.assertEqual(instances.content_sha256(*build(same)[:2]), instances.content_sha256(*build(same)[:2]))
        self.assertNotEqual(instances.content_sha256(*build(same)[:2]), instances.content_sha256(*build(other)[:2]))

    def test_the_density_is_met_or_out_of_reach(self):
        W, _ = connectivity.relative_probabilities("banded", 40, np.random.default_rng(0))
        P, expected, capped = connectivity.with_density(W, 0.1)
        self.assertAlmostEqual(P[np.triu_indices(40, 1)].mean(), 0.1, places=5)
        self.assertEqual((round(expected, 5), capped), (0.1, False))
        half = np.kron(np.eye(2), np.ones((2, 2))) - np.eye(4)         # two pairs of six
        self.assertEqual(connectivity.with_density(half, 0.5)[1:], (2 / 6, True))

    def test_unknown_kinds(self):
        for wrong in (settings(magnitude="cauchy"), settings(sign="positive"), settings(field="strong"), settings(family="star", level=1.)):
            with self.assertRaises(ValueError):
                build(wrong)


class Files(unittest.TestCase):
    def test_written_and_read_again(self):
        wanted = [dataclasses.replace(settings(seed=k), instance_id=f"x{k}") for k in range(3)]
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "instances"
            rows = generate(folder, wanted, 1)
            for s, digest in zip(wanted, rows.content_sha256):
                Q, h = instances.matrix("generated", s.instance_id, generated=folder / paths.GENERATED_INSTANCES.name)
                self.assertEqual(instances.content_sha256(Q, h), digest)
                np.testing.assert_array_equal(h, build(s)[1])
            with self.assertRaises(SystemExit), mock.patch("qubo_portfolio.instances.generate.write"):
                generate(folder, wanted, 1)


if __name__ == "__main__":
    unittest.main()
