import numpy as np
import pandas as pd
import pytest

from housing.data import FEATURES, PRICE_CAP, TARGET, add_features, get_xy, haversine_km, load
from housing.splits import spatial_folds


@pytest.fixture(scope="module")
def df():
    return load()


def test_capped_rows_dropped(df):
    assert (df[TARGET] < PRICE_CAP).all()


def test_no_missing_after_features(df):
    feats = add_features(df)
    assert not feats[FEATURES].isna().any().any()


def test_single_row_matches_batch(df):
    # the api sends one row at a time, it has to come out the same as in training
    batch = add_features(df)[FEATURES].iloc[123].to_numpy()
    single = add_features(df.iloc[[123]])[FEATURES].iloc[0].to_numpy()
    assert np.allclose(batch, single)


def test_missing_bedrooms_get_filled():
    row = pd.DataFrame([{"longitude": -122.2, "latitude": 37.8, "housing_median_age": 30,
                         "total_rooms": 1000, "total_bedrooms": np.nan, "population": 500,
                         "households": 200, "median_income": 4.0, "ocean_proximity": "INLAND",
                         TARGET: np.nan}])
    out = add_features(row)
    assert 150 < out["total_bedrooms"].iloc[0] < 250


def test_haversine_sf_to_la():
    # real distance is about 559 km
    assert 550 < haversine_km(37.7749, -122.4194, 34.0522, -118.2437) < 570


def test_target_is_log(df):
    _, y = get_xy(df)
    assert 9 < y.min() and y.max() < np.log(PRICE_CAP)


def test_spatial_folds_dont_share_regions(df):
    folds, groups = spatial_folds(df.latitude.values, df.longitude.values, k=5, n_regions=25)
    for tr, te in folds:
        assert not set(groups[tr]) & set(groups[te])
