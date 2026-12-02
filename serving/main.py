"""Serve one-hour-ahead forecasts from the fitted traffic pipeline."""

from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from modeling import MODEL_FEATURES

MODEL_PATH = Path(__file__).resolve().parent / "models" / "traffic_model.joblib"


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model missing at {MODEL_PATH}. Run python train_model.py first.")
    app.state.model = joblib.load(MODEL_PATH)
    yield


# The application title appears on the interactive docs page.
app = FastAPI(
    title="Mobile Traffic Forecasting API",
    description="Forecast hourly mobile internet activity for Milan grid square 1.",
    version="1.0.0",
    lifespan=lifespan,
)


# Define the four required fields in the request body.
class TrafficInput(BaseModel):
    lag_1: float = Field(allow_inf_nan=False, examples=[80.5], description="Activity one hour earlier.")
    lag_2: float = Field(allow_inf_nan=False, examples=[75.2], description="Activity two hours earlier.")
    lag_24: float = Field(allow_inf_nan=False, examples=[90.0], description="Activity 24 hours earlier.")
    hour: int = Field(ge=0, le=23, examples=[9], description="Start hour of the forecast in Europe/Rome.")


class PredictionResponse(BaseModel):
    prediction: float


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).with_name("index.html"), media_type="text/html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/echo", response_model=TrafficInput)
def echo(data: TrafficInput):
    """Validate and echo the traffic features."""
    return data


@app.post("/predict", response_model=PredictionResponse)
def predict(data: TrafficInput, request: Request):
    """Forecast activity in relative units for the requested hour."""
    features = pd.DataFrame([data.model_dump()], columns=MODEL_FEATURES)
    prediction = request.app.state.model.predict(features)[0]
    return PredictionResponse(prediction=float(prediction))
