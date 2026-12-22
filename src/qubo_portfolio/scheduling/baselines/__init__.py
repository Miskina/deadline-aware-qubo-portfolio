"""The baselines of the paper's run (Sec. 5 "Baselines"; design notes 16, 18, 19), executed like every plan (LaunchOrder, then
simulate.run).

One call per job, planned on the point values at B' (the predicted value of the longest call that fits):

    steps.py        planned_n, the own-length cap (DEPARTURES F1), PointPrediction and point_values
    greedy.py       HardwareAwareGreedy (greedy), GreedyStart (the local search's start from it)
    job_by_job.py   JobByJob (job by job, more couplings first; or the hash order)
    queues.py       AlgorithmQueue (one algorithm, queued over the devices that run it)
    single_best.py  pick_single_best (on validation), SingleBest

One call per job, planned on the predicted curves, the pairs fixed first:

    pairs_first.py  PairsFirst with pairs_by_quality (best pair first) or pairs_by_time
    modos.py        Modos (adapted Módos et al.)

Without predictions of the job's value, tuned on training batches; one call per job on every device, or on one:

    static.py       Recipe, recipes, StaticPortfolio
"""
from .greedy import GreedyStart, HardwareAwareGreedy, hardware_aware_greedy, instance_order, least_knot
from .job_by_job import JobByJob, independent_first_available, rank_costs, size_order
from .modos import Modos
from .pairs_first import PairsFirst, pairs_by_quality, pairs_by_time
from .queues import AlgorithmQueue, algo_queue
from .single_best import SingleBest, method_order, pick_single_best
from .static import Recipe, StaticPortfolio, recipes
from .steps import OwnEnd, PointPrediction, masked, planned_n, point_values

__all__ = ["AlgorithmQueue", "GreedyStart", "HardwareAwareGreedy", "JobByJob", "Modos", "OwnEnd", "PairsFirst",
           "PointPrediction", "Recipe", "SingleBest", "StaticPortfolio",
           "algo_queue", "hardware_aware_greedy", "independent_first_available", "instance_order", "least_knot", "masked",
           "method_order", "pairs_by_quality", "pairs_by_time", "pick_single_best", "planned_n", "point_values", "rank_costs",
           "recipes", "size_order"]
