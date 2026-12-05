"""FastAPI inference service. The model is loaded once at startup."""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.ml_pipeline import load_pipeline

MODEL_PATH = os.getenv("MODEL_PATH", "/models/model.pkl")
state: dict[str, Any] = {}


class PredictionRequest(BaseModel):
    instances: list[dict[str, Any]] = Field(
        ..., min_length=1, description="Rows with the same feature names used for training"
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(MODEL_PATH)
    if not path.exists():
        raise RuntimeError(
            f"Model not found at {path}. Run the train service before starting the API."
        )
    state["pipeline"] = load_pipeline(path)
    yield
    state.clear()


app = FastAPI(title="Airbnb price prediction API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "pipeline" in state}


@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        frame = pd.DataFrame(request.instances)
        predictions = state["pipeline"].predict(frame)
        return {"predictions": [float(value) for value in predictions]}
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
