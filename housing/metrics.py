import numpy as np


def report(y_log_true, y_log_pred) -> dict:
    # models predict log price, but people care about dollars, so report both
    true, pred = np.exp(y_log_true), np.exp(y_log_pred)
    err = pred - true
    ss_res = ((y_log_true - y_log_pred) ** 2).sum()
    ss_tot = ((y_log_true - y_log_true.mean()) ** 2).sum()
    return {
        "mae_usd": float(np.abs(err).mean()),
        "rmse_usd": float(np.sqrt((err ** 2).mean())),
        "mape_pct": float((np.abs(err) / true).mean() * 100),
        "r2_log": float(1 - ss_res / ss_tot),
        "within_10pct": float((np.abs(err) / true <= 0.10).mean() * 100),
    }
