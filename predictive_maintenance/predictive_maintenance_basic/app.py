import os
import time
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from common import FEATURES, MODEL_PATH, THRESHOLD, risk_level

MODEL_VERSION = os.getenv("MODEL_VERSION", "1.0.0")
state = {"model": None}


class MachineTelemetryInput(BaseModel):
    air_temperature: float = Field(gt=250, lt=350)
    process_temperature: float = Field(gt=250, lt=400)
    rotational_speed: float = Field(gt=0, le=10000)
    torque: float = Field(ge=0, le=200)
    tool_wear: float = Field(ge=0, le=1000)
    product_type: Literal["L", "M", "H"]


class PredictionResponse(BaseModel):
    failure_probability: float
    failure_predicted: bool
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    model_version: str
    inference_latency_ms: float


@asynccontextmanager
async def lifespan(app):
    try:
        state["model"] = joblib.load(os.getenv("MODEL_PATH", MODEL_PATH))
    except (FileNotFoundError, OSError):
        state["model"] = None
    yield


app = FastAPI(title="Predictive Maintenance API", lifespan=lifespan)


@app.get("/health")
def health():
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: MachineTelemetryInput):
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    started = time.perf_counter()
    frame = pd.DataFrame([payload.model_dump()])[FEATURES]
    probability = float(state["model"].predict_proba(frame)[0, 1])
    latency = (time.perf_counter() - started) * 1000
    return PredictionResponse(
        failure_probability=round(probability, 4),
        failure_predicted=probability >= THRESHOLD,
        risk_level=risk_level(probability),
        model_version=MODEL_VERSION,
        inference_latency_ms=round(latency, 3),
    )
