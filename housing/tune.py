# random search over gradient boosting settings.
# tuned with spatial CV on the training set only, so the test numbers stay honest.

from __future__ import annotations

import numpy as np

from .metrics import report
from .models import gbm

SPACE = {
    "learning_rate": [0.02, 0.04, 0.06, 0.1],
    "max_leaf_nodes": [15, 31, 48, 63, 127],
    "min_samples_leaf": [5, 10, 20, 40, 80],
    "l2_regularization": [0.0, 0.1, 1.0, 5.0],
    "max_iter": [300, 600, 1000],
}


def random_search(X, y, folds, n_trials: int = 30, seed: int = 0):
    rng = np.random.default_rng(seed)
    trials = []
    for t in range(n_trials):
        params = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
        maes = []
        for tr, va in folds:
            m = gbm(**params).fit(X[tr], y[tr])
            maes.append(report(y[va], m.predict(X[va]))["mae_usd"])
        trials.append({**params, "cv_mae_usd": float(np.mean(maes))})
        print(f"  trial {t + 1:2d}/{n_trials}  mae ${np.mean(maes):,.0f}  {params}", flush=True)
    trials.sort(key=lambda r: r["cv_mae_usd"])
    return trials
