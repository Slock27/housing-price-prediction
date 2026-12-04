"""full experiment: compare models under random vs spatial CV, tune the GBM, train the final model

python scripts/run_experiment.py
"""

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from housing.data import FEATURES, get_xy, load  # noqa: E402
from housing.metrics import report  # noqa: E402
from housing.models import MODELS, gbm  # noqa: E402
from housing.splits import random_folds, spatial_folds  # noqa: E402
from housing.tune import random_search  # noqa: E402

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def cross_val(make_model, X, y, folds):
    pred = np.zeros_like(y)
    for tr, te in folds:
        pred[te] = make_model().fit(X[tr], y[tr]).predict(X[te])
    return report(y, pred), pred


def main():
    df = load()
    X, y = get_xy(df)
    print(f"{len(df):,} block groups, {X.shape[1]} features")

    rnd = random_folds(len(y))
    spa, regions = spatial_folds(df.latitude.values, df.longitude.values)
    np.save(OUT / "regions.npy", regions)

    rows, oof = [], {}
    for name, make in MODELS.items():
        for split_name, folds in [("random", rnd), ("spatial", spa)]:
            t0 = time.time()
            r, pred = cross_val(make, X, y, folds)
            rows.append({"model": name, "split": split_name, **r, "seconds": round(time.time() - t0, 1)})
            oof[(name, split_name)] = pred
            print(f"{name:18s} {split_name:8s} MAE ${r['mae_usd']:>8,.0f}  MAPE {r['mape_pct']:5.1f}%  "
                  f"R2 {r['r2_log']:.3f}  ({time.time() - t0:.0f}s)", flush=True)

    # tune GBM with spatial CV (the harder, more honest setting)
    print("\ntuning gradient boosting (spatial CV)...")
    trials = random_search(X, y, spa, n_trials=30)
    pd.DataFrame(trials).to_csv(OUT / "tuning_trials.csv", index=False)
    best = {k: v for k, v in trials[0].items() if k != "cv_mae_usd"}
    for split_name, folds in [("random", rnd), ("spatial", spa)]:
        r, pred = cross_val(lambda: gbm(**best), X, y, folds)
        rows.append({"model": "gradient boosting (tuned)", "split": split_name, **r, "seconds": None})
        oof[("gradient boosting (tuned)", split_name)] = pred
        print(f"tuned gbm          {split_name:8s} MAE ${r['mae_usd']:>8,.0f}  MAPE {r['mape_pct']:5.1f}%")

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "cv_results.csv", index=False)
    pd.DataFrame({"y_log": y, "spatial_pred_log": oof[("gradient boosting (tuned)", "spatial")],
                  "random_pred_log": oof[("gradient boosting (tuned)", "random")],
                  "lat": df.latitude, "lon": df.longitude, "region": regions}).to_csv(OUT / "oof_predictions.csv", index=False)

    # final model on all data for the API
    final = gbm(**best).fit(X, y)
    joblib.dump({"model": final, "features": FEATURES, "params": best}, OUT / "model.joblib")
    (OUT / "best_params.json").write_text(json.dumps(best, indent=2))
    print("\nsaved final model + results")


if __name__ == "__main__":
    main()
