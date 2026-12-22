"""The static time-shared portfolio and its tuning (design note 19) on constructed batches: the calls and shares of both patterns,
the cap, more jobs than devices, the tie rule, the drawn batches."""
import unittest

import numpy as np
import pandas as pd

from qubo_portfolio.data import batches
from qubo_portfolio.fitting import static_portfolio
from qubo_portfolio.scheduling.baselines.static import Recipe, StaticPortfolio, recipes
from qubo_portfolio.scheduling.problem import Batch, Call, calls

CONFS = {"A/cpu": "cpu", "B/cpu": "cpu", "B/gpu": "gpu"}
UNCAPPED = dict.fromkeys(CONFS, 10**9)


def batch(jobs, planning_ms=100.0, F=10.0, s=1.0, margins=(1.0, 1.0)):
    types, C = ("cpu", "gpu"), len(CONFS)
    accepts = np.array([[t == d for d in types] for t in CONFS.values()], bool)
    return Batch(tuple(f"j{k}" for k in range(jobs)), types, tuple(CONFS), accepts, np.full((jobs, C), F), np.full((jobs, C), s),
                 np.tile(margins, (C, 1)), np.ones(C, np.int64), np.full(jobs, 0.5), planning_ms + 5.0, planning_ms)


def planned(recipe, b, caps=UNCAPPED):
    plan = StaticPortfolio(Recipe.parse(recipe), caps).plan(b).plan
    return [calls(plan, j) for j in b.jobs]


class Recipes(unittest.TestCase):
    def test_every_choice_of_both_patterns_in_the_run_s_order(self):
        self.assertEqual([r.name for r in recipes(("cpu", "gpu"), CONFS)],
                         ["one:A/cpu|B/gpu", "one:B/cpu|B/gpu", "all:A/cpu|B/gpu", "all:B/cpu|B/gpu"])

    def test_name_and_parse(self):
        r = Recipe("all", ("A/cpu", "B/gpu"))
        self.assertEqual(Recipe.parse(r.name), r)
        with self.assertRaises(ValueError):
            Recipe("some", ("A/cpu",))


class Calls(unittest.TestCase):
    def test_all_gives_every_job_an_even_share_of_every_device(self):
        # share 100 / 2 = 50, set-up 10, 1 ms per iteration
        want = (Call(0, "A/cpu", 40), Call(1, "B/gpu", 40))
        self.assertEqual(planned("all:A/cpu|B/gpu", batch(2)), [want, want])

    def test_one_gives_each_job_its_device_with_all_the_time(self):
        self.assertEqual(planned("one:A/cpu|B/gpu", batch(2)), [(Call(0, "A/cpu", 90),), (Call(1, "B/gpu", 90),)])

    def test_more_jobs_than_devices(self):
        # one: jobs 0, 2 on device 0 and 1 on device 1, each with 100 / ceil(3 / 2) = 50; all: 100 / 4 = 25 each
        self.assertEqual(planned("one:A/cpu|B/gpu", batch(3)),
                         [(Call(0, "A/cpu", 40),), (Call(1, "B/gpu", 40),), (Call(0, "A/cpu", 40),)])
        self.assertEqual(planned("all:A/cpu|B/gpu", batch(4)), [(Call(0, "A/cpu", 15), Call(1, "B/gpu", 15))] * 4)

    def test_margins_enlarge_the_planned_times(self):
        # set-up 10 x 1.5 = 15, 2 ms per iteration, share 50
        self.assertEqual(planned("all:A/cpu|B/gpu", batch(2, margins=(1.5, 2.0)))[0][0].N, 17)

    def test_cap_per_configuration(self):
        got = planned("all:A/cpu|B/gpu", batch(2), dict(UNCAPPED, **{"B/gpu": 7}))
        self.assertEqual(got[0], (Call(0, "A/cpu", 40), Call(1, "B/gpu", 7)))

    def test_no_call_when_the_set_up_exceeds_the_share(self):
        self.assertEqual(planned("all:A/cpu|B/gpu", batch(2, F=50.1)), [(), ()])
        self.assertEqual([c.N for c in planned("all:A/cpu|B/gpu", batch(2, F=50.0))[0]], [0, 0])   # set-up only: a call of 0
        self.assertEqual(planned("one:A/cpu|B/gpu", batch(2, F=50.1))[0], (Call(0, "A/cpu", 49),))

    def test_a_recipe_of_another_layout_is_refused(self):
        with self.assertRaises(ValueError):
            planned("all:A/cpu", batch(2))


class Choice(unittest.TestCase):
    def losses(self, rows):
        return pd.DataFrame(rows, columns=pd.Index(static_portfolio.COLUMNS))

    def test_lowest_mean_per_layout_and_deadline(self):
        t = self.losses([("L", 500, "one:x", 0, 1.0), ("L", 500, "all:x", 0, 4.0), ("L", 500, "one:x", 1, 3.0),
                         ("L", 500, "all:x", 1, 1.0), ("L", 1000, "one:x", 0, 2.0), ("L", 1000, "all:x", 0, -1.0)])
        m = static_portfolio.mean_losses(t)
        self.assertEqual(list(m.itertuples(index=False, name=None)),
                         [("L", 500, "one:x", 2.0), ("L", 500, "all:x", 2.5), ("L", 1000, "one:x", 2.0), ("L", 1000, "all:x", -1.0)])
        self.assertEqual(list(static_portfolio.choose(m).recipe), ["one:x", "all:x"])

    def test_equal_means_go_to_the_first_name(self):
        t = self.losses([("L", 500, "one:x", 0, 1.0), ("L", 500, "all:y", 0, 1.0), ("L", 500, "all:x", 0, 1.0)])
        self.assertEqual(list(static_portfolio.choose(static_portfolio.mean_losses(t)).recipe), ["all:x"])

    def test_charge_is_added_before_it_is_subtracted(self):
        self.assertEqual(static_portfolio.planning_ms(0.3, 0.1, 0.2), 0.3 - (0.1 + 0.2))
        self.assertNotEqual(static_portfolio.planning_ms(0.3, 0.1, 0.2), 0.3 - 0.1 - 0.2)


class Batches(unittest.TestCase):
    def test_a_permutation_in_groups_without_the_rest(self):
        names = [f"x{k}" for k in range(11)]
        got = batches.draw(names, 3)
        self.assertEqual([len(b) for b in got], [3, 3, 3])
        self.assertEqual(len({x for b in got for x in b}), 9)
        self.assertEqual(got, batches.draw(names, 3))
        self.assertNotEqual(got, batches.draw(names, 3, seed=1))

    def test_stored_training_batches_are_the_drawn_ones(self):
        from qubo_portfolio.data import datasets
        names = datasets.split("paper", "train")
        for size in (2, 3, 4, 6, 8):
            self.assertEqual(batches.stored("training_batches", "train", size), batches.draw(names, size))


if __name__ == "__main__":
    unittest.main()
