# small FastAPI service that serves the trained model
#   uvicorn housing.api:app --reload
# then open http://localhost:8000/docs to try it

from __future__ import annotations

from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .data import FEATURES, add_features

MODEL_PATH = Path(__file__).resolve().parents[1] / "results" / "model.joblib"

app = FastAPI(title="CA housing price API", version="0.1.0",
              description="Predicts median home value for a California block group (1990 census data).")
_bundle = None


def get_model():
    global _bundle
    if _bundle is None:
        if not MODEL_PATH.exists():
            raise HTTPException(503, "model not trained yet, run scripts/run_experiment.py first")
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


class BlockGroup(BaseModel):
    longitude: float = Field(..., ge=-124.5, le=-114.0, examples=[-122.25])
    latitude: float = Field(..., ge=32.5, le=42.0, examples=[37.85])
    housing_median_age: float = Field(..., ge=0, le=100, examples=[30])
    total_rooms: float = Field(..., gt=0, examples=[2000])
    total_bedrooms: float | None = Field(None, gt=0, examples=[400])
    population: float = Field(..., gt=0, examples=[1000])
    households: float = Field(..., gt=0, examples=[380])
    median_income: float = Field(..., gt=0, le=20, description="in tens of thousands of USD", examples=[5.2])
    ocean_proximity: Literal["INLAND", "<1H OCEAN", "NEAR OCEAN", "NEAR BAY", "ISLAND"] = "<1H OCEAN"


class Prediction(BaseModel):
    predicted_value_usd: float
    note: str = "1990 census dollars, trained on block groups under the $500k census cap"


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


@app.post("/predict", response_model=Prediction)
def predict(block: BlockGroup):
    bundle = get_model()
    row = pd.DataFrame([block.model_dump()])
    feats = add_features(row.assign(median_house_value=np.nan))
    log_price = bundle["model"].predict(feats[FEATURES].to_numpy(np.float32))[0]
    return Prediction(predicted_value_usd=round(float(np.exp(log_price)), -2))


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(blocks: list[BlockGroup]):
    if len(blocks) > 1000:
        raise HTTPException(413, "max 1000 rows per request")
    bundle = get_model()
    rows = pd.DataFrame([b.model_dump() for b in blocks]).assign(median_house_value=np.nan)
    feats = add_features(rows)
    preds = np.exp(bundle["model"].predict(feats[FEATURES].to_numpy(np.float32)))
    return [Prediction(predicted_value_usd=round(float(p), -2)) for p in preds]
