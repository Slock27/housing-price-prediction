# the models I compare. all of them take log-price targets.

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class MedianBaseline:
    # "just guess the median" - anything worse than this is broken
    def fit(self, X, y):
        self.m = float(np.median(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.m)


def ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def gbm(**params):
    defaults = dict(max_iter=600, learning_rate=0.06, max_leaf_nodes=48, min_samples_leaf=20,
                    l2_regularization=0.1, random_state=0)
    defaults.update(params)
    return HistGradientBoostingRegressor(**defaults)


class MLP(nn.Module):
    def __init__(self, n_in: int, hidden: int = 256, depth: int = 3, dropout: float = 0.1):
        super().__init__()
        layers, d = [], n_in
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.BatchNorm1d(hidden), nn.SiLU(), nn.Dropout(dropout)]
            d = hidden
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class TorchRegressor:
    """small sklearn-style wrapper so the MLP plugs into the same CV loop as everything else"""

    def __init__(self, epochs: int = 120, lr: float = 2e-3, batch: int = 256, hidden: int = 256,
                 depth: int = 3, dropout: float = 0.1, weight_decay: float = 1e-4, seed: int = 0):
        self.__dict__.update(locals())
        del self.__dict__["self"]

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        self.scaler = StandardScaler().fit(X)
        Xt = torch.tensor(self.scaler.transform(X), dtype=torch.float32)
        self.y_mu, self.y_sd = float(y.mean()), float(y.std())
        yt = torch.tensor((y - self.y_mu) / self.y_sd, dtype=torch.float32)

        self.model = MLP(X.shape[1], self.hidden, self.depth, self.dropout)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        steps = self.epochs * ((len(Xt) + self.batch - 1) // self.batch)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps)
        loss_fn = nn.HuberLoss(delta=1.0)  # a bit more robust to the weird blocks than plain MSE
        self.model.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), self.batch):
                b = perm[i:i + self.batch]
                if len(b) < 2:  # batchnorm can't handle a batch of 1
                    continue
                opt.zero_grad()
                loss_fn(self.model(Xt[b]), yt[b]).backward()
                opt.step()
                sched.step()
        return self

    @torch.no_grad()
    def predict(self, X):
        self.model.eval()
        Xt = torch.tensor(self.scaler.transform(X), dtype=torch.float32)
        return self.model(Xt).numpy() * self.y_sd + self.y_mu


MODELS = {
    "median baseline": MedianBaseline,
    "ridge regression": ridge,
    "gradient boosting": gbm,
    "pytorch mlp": TorchRegressor,
}
