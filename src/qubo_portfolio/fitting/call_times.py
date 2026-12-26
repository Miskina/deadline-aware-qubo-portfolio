"""The call times of the training instances, predicted and measured: what the static portfolio and the predictors are tuned on."""
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .. import paths
from ..prediction import timing
from .timing import training_data
from .timing.fit import RUN_FITS


def of_training(names: Sequence[str], pools: Sequence[str], configurations: Sequence[str],
                models: Path = paths.TIMING_MODELS, features: Path | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(F-hat, s-hat, F, s) in ms, each (instances, configurations). REPRODUCTION ONLY through timing.run_predict (the inputs as the
    run built them); the measured times are the rows the call-time models were fitted on. `features`: the features folder, by default the stored one."""
    F_hat, s_hat = timing.run_predict(timing.load_models(models), configurations, names, pools, features=features)
    F, s = np.full_like(F_hat, np.nan), np.full_like(s_hat, np.nan)
    for fit in RUN_FITS:
        rows = training_data.training_rows(fit.description, fit.measured_as, "train", fit.steps, production_only=True)
        rows = rows.set_index("instance", verify_integrity=True).loc[list(names)]
        c = configurations.index(fit.configuration)
        F[:, c], s[:, c] = rows.F_ms.to_numpy(float), rows.s_ms.to_numpy(float)
    return F_hat, s_hat, F, s
