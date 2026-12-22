"""Performance prediction (paper, Sec. 4.2): what a call achieves, as a weighted set of training profiles.

    weights.py            Standardiser; the weightings Forest, NearestNeighbours, TrainingMean (`Weighting`); top_k
    store.py              load_standardiser, load_train, quality_features: the stored models and feature tables
    training_profiles.py  TrainingProfiles (the training instances' 11 lowest runs), SlopeChanges (their curves in log N)
    prediction.py         WeightedMeanValue (q-hat), NeighbourProfiles (the possible profiles), ProfilePrediction (the Prediction)
    training_mean.py      the training mean: water-filling's values by the run's uniform path, the local search's one
                          pseudo-neighbour (training_mean.training_mean, TrainingMeanPrediction, UniformValue, MeanProfile,
                          local_search_charge; the function is not re-exported here, it would hide the module of its name)

`predict` puts them together: the weights of a weighting for the query features, then the planners' views of them.
`predict(TrainingMean(...))` is not the run's training mean under water-filling or the local search (docs/DEPARTURES.md G4): use
`training_mean.training_mean`. It is the run's point values of the training mean in the one-call baselines (`prediction.point`).
"""
from collections.abc import Mapping, Sequence

import numpy as np

from ...scheduling.problem import RANK
from .prediction import DECIMALS, NeighbourProfiles, ProfilePrediction, WeightedMeanValue, log_steps
from .store import load_standardiser, load_train, quality_features
from .training_mean import MeanProfile, TrainingMeanPrediction, UniformValue, local_search_charge
from .training_profiles import NEAR_ZERO, SlopeChanges, TrainingProfiles
from .weights import FOREST_TOP, Forest, NearestNeighbours, Standardiser, TrainingMean, Weighting, top_k

__all__ = ["DECIMALS", "FOREST_TOP", "Forest", "MeanProfile", "NEAR_ZERO", "NearestNeighbours", "NeighbourProfiles",
           "ProfilePrediction", "RANK", "SlopeChanges", "Standardiser", "TrainingMean", "TrainingMeanPrediction", "TrainingProfiles",
           "UniformValue", "WeightedMeanValue", "Weighting", "load_standardiser", "load_train", "local_search_charge", "log_steps",
           "predict", "quality_features", "top_k"]


def predict(weighting: Weighting, x: np.ndarray, names: Sequence[str], training: TrainingProfiles, profile_set: Mapping[str, str],
            k: int | None = None) -> ProfilePrediction:
    """The prediction of a weighting (Forest, NearestNeighbours, TrainingMean) for the standardised query features x of `names`:
    predicted values from all its weights, possible profiles from its k largest (`top_k`, renormalised; all when None)."""
    W = weighting.weights(x)
    return ProfilePrediction(training, names, W, W if k is None else top_k(W, k), profile_set)
