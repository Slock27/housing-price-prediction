# train/test splitting. this is the part I found most interesting.
#
# a random split puts neighbors of the same street in both train and test, so the model
# can basically look up the answer from the house next door. that's not what happens in
# real life, where you'd want to price homes in an area you have less data on.
# so I also do a "spatial" split: cluster the map into regions and hold out whole regions.

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold, KFold


def random_folds(n: int, k: int = 5, seed: int = 0):
    return list(KFold(k, shuffle=True, random_state=seed).split(np.arange(n)))


def region_labels(lat, lon, n_regions: int = 25, seed: int = 0) -> np.ndarray:
    coords = np.column_stack([lat, lon])
    return KMeans(n_regions, n_init=10, random_state=seed).fit_predict(coords)


def spatial_folds(lat, lon, k: int = 5, n_regions: int = 25, seed: int = 0):
    groups = region_labels(lat, lon, n_regions, seed)
    return list(GroupKFold(k).split(np.zeros(len(groups)), groups=groups)), groups
