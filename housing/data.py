# loading + cleaning + feature engineering for the california housing data (1990 census)
# each row is a "block group" (a few hundred to a few thousand people), not a single house

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "housing.csv"
TARGET = "median_house_value"
PRICE_CAP = 500_001  # the census capped values here, so anything at the cap is really ">= 500k"

# rough centers of the big metro areas. distance to these ended up being one of the best features
CITIES = {
    "sf": (37.7749, -122.4194),
    "la": (34.0522, -118.2437),
    "sd": (32.7157, -117.1611),
    "sj": (37.3382, -121.8863),
    "sac": (38.5816, -121.4944),
}
OCEAN_ORDER = {"INLAND": 0, "<1H OCEAN": 1, "NEAR OCEAN": 2, "NEAR BAY": 2, "ISLAND": 3}

# computed once from the training data and hardcoded, so a single row coming into the API
# gets exactly the same treatment as the training set (can't take a median of one row)
BEDROOM_RATIO = 0.2046   # median total_bedrooms / total_rooms
CLIP = {"rooms_per_household": 10.35, "people_per_household": 5.41}  # 99th percentiles


def load(path: Path | str = DATA_PATH, drop_capped: bool = True) -> pd.DataFrame:
    df = pd.read_csv(path)
    if drop_capped:
        # 4.7% of rows sit exactly at the cap. keeping them teaches the model a fake ceiling,
        # so I drop them and say so in the readme instead of pretending they're real prices
        df = df[df[TARGET] < PRICE_CAP]
    return df.reset_index(drop=True)


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    # 207 rows are missing total_bedrooms. fill with the typical bedrooms/rooms ratio
    # instead of a global median (a 3000-room block shouldn't get the same count as a 300-room one)
    out["total_bedrooms"] = out["total_bedrooms"].fillna(out["total_rooms"] * BEDROOM_RATIO)

    # raw totals depend on how big the block is, per-household numbers are what actually matter
    out["rooms_per_household"] = out["total_rooms"] / out["households"]
    out["bedrooms_ratio"] = out["total_bedrooms"] / out["total_rooms"]
    out["people_per_household"] = out["population"] / out["households"]

    for name, (lat, lon) in CITIES.items():
        out[f"dist_{name}"] = haversine_km(out["latitude"], out["longitude"], lat, lon)
    out["dist_nearest_city"] = out[[f"dist_{c}" for c in CITIES]].min(axis=1)

    out["ocean"] = out["ocean_proximity"].map(OCEAN_ORDER).astype(float)
    # some columns have huge outliers (one block has 1243 people per household, probably a dorm or prison)
    for col, cap in CLIP.items():
        out[col] = out[col].clip(upper=cap)
    return out


FEATURES = [
    "longitude", "latitude", "housing_median_age", "median_income",
    "rooms_per_household", "bedrooms_ratio", "people_per_household", "population", "households",
    "dist_sf", "dist_la", "dist_sd", "dist_sj", "dist_sac", "dist_nearest_city", "ocean",
]


def get_xy(df: pd.DataFrame):
    feats = add_features(df)
    # predict log price: errors become relative (10% off is 10% off for a $100k or $450k home)
    return feats[FEATURES].to_numpy(np.float32), np.log(feats[TARGET].to_numpy(np.float64))
