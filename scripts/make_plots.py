"""makes the charts in the readme from results/

python scripts/make_plots.py
"""

import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from housing.data import FEATURES, get_xy, load  # noqa: E402
from housing.models import gbm  # noqa: E402
from housing.splits import spatial_folds  # noqa: E402

RES, ASSETS = ROOT / "results", ROOT / "assets"
ASSETS.mkdir(exist_ok=True)
BG, FG, GRID, MUTED = "#0d111a", "#c9d1d9", "#2a3142", "#8b949e"
BLUE, ORANGE = "#4cc9f0", "#f0a04b"


def style(ax):
    ax.set_facecolor(BG)
    ax.tick_params(colors=FG)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)


# 1) random vs spatial error per model
res = pd.read_csv(RES / "cv_results.csv")
order = ["median baseline", "ridge regression", "pytorch mlp", "gradient boosting", "gradient boosting (tuned)"]
piv = res.pivot(index="model", columns="split", values="mae_usd").loc[order] / 1000
fig, ax = plt.subplots(figsize=(8, 4.2), facecolor=BG)
style(ax)
y = np.arange(len(order))
ax.barh(y + 0.2, piv["random"], 0.38, color=MUTED, label="random split (neighbors leak into test)")
ax.barh(y - 0.2, piv["spatial"], 0.38, color=BLUE, label="spatial split (whole regions held out)")
for i, (r, s) in enumerate(zip(piv["random"], piv["spatial"])):
    ax.text(r + 1, i + 0.2, f"${r:.0f}k", va="center", color=MUTED, fontsize=9)
    ax.text(s + 1, i - 0.2, f"${s:.0f}k", va="center", color=FG, fontsize=9)
ax.set_yticks(y, order, color=FG)
ax.invert_yaxis()
ax.set_xlabel("mean absolute error (thousands of USD, lower is better)", color=FG)
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
leg = ax.legend(frameon=False, loc="lower right", fontsize=9)
for t in leg.get_texts():
    t.set_color(FG)
fig.tight_layout()
fig.savefig(ASSETS / "random_vs_spatial.png", dpi=150, facecolor=BG)
plt.close(fig)

# 2) map: held-out regions + where the tuned model is off (spatial CV predictions)
oof = pd.read_csv(RES / "oof_predictions.csv")
pct = (np.exp(oof.spatial_pred_log) - np.exp(oof.y_log)) / np.exp(oof.y_log) * 100
fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), facecolor=BG)
for ax in axes:
    style(ax)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_aspect(1.2)
    for sp in ax.spines.values():
        sp.set_visible(False)
axes[0].scatter(oof.lon, oof.lat, c=oof.region, cmap="tab20", s=2)
axes[0].set_title("25 regions used for spatial CV", color=FG, fontsize=11)
sc = axes[1].scatter(oof.lon, oof.lat, c=pct.clip(-60, 60), cmap="coolwarm", s=2, vmin=-60, vmax=60)
axes[1].set_title("error when the region was never seen (%)", color=FG, fontsize=11)
cb = fig.colorbar(sc, ax=axes[1], fraction=0.04)
cb.ax.tick_params(colors=FG)
cb.set_label("predicted vs actual (%)  blue = too low, red = too high", color=FG, fontsize=8)
fig.tight_layout()
fig.savefig(ASSETS / "error_map.png", dpi=150, facecolor=BG)
plt.close(fig)

# 3) permutation importance on a held-out region fold
df = load()
X, y = get_xy(df)
folds, _ = spatial_folds(df.latitude.values, df.longitude.values)
params = joblib.load(RES / "model.joblib")["params"]
tr, te = folds[0]
m = gbm(**params).fit(X[tr], y[tr])
imp = permutation_importance(m, X[te], y[te], n_repeats=5, random_state=0, scoring="neg_mean_absolute_error")
s = pd.Series(imp.importances_mean, index=FEATURES).sort_values().tail(10)
s.to_csv(RES / "feature_importance.csv")
fig, ax = plt.subplots(figsize=(7, 4), facecolor=BG)
style(ax)
ax.barh(s.index, s.values, color=BLUE)
ax.set_yticks(range(len(s)), s.index, color=FG)
ax.set_xlabel("increase in error when the feature is shuffled (log-price MAE)", color=FG)
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(ASSETS / "feature_importance.png", dpi=150, facecolor=BG)
plt.close(fig)
print("plots saved to assets/")
