"""Training the performance predictors (paper, Sec. 4.2 and App. B "Predictors, baselines and tuning").

    training_set.py   the training instances and their features
    targets.py        what the forest learns from: every algorithm's binned draws along its profile
    forest.py         growing the trees
    folds.py          three folds of the training instances, copies of a graph together
    tuning.py         the hyperparameters, by the choice of a configuration per held-out instance
    fit.py            the command: trains both predictors into a new folder
"""
