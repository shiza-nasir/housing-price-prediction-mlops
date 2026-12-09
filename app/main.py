import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from contextlib import asynccontextmanager

import joblib
import numpy as np

from fastapi import FastAPI, BackgroundTasks, HTTPException
from app.schemas import (
    PropertyInput,
    BatchPredictionInput
)


BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "artifacts" / "champion" / "model.joblib"
METRICS_PATH = BASE_DIR / "artifacts" / "champion" / "metrics.json"

BATCH_STATS_PATH = BASE_DIR / "artifacts" / "batch_stats.json"
LOG_PATH = BASE_DIR / "artifacts" / "prediction_log.jsonl"

FEATURE_COLUMNS = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude"
]

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("propval-api")

state = {
    "model": None,
    "metrics": None,
    "request_count": 0
}


def load_champion():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Champion model missing: {MODEL_PATH}"
        )

    if not METRICS_PATH.exists():
        raise FileNotFoundError(
            f"Champion metrics missing: {METRICS_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    with open(METRICS_PATH, "r") as file:
        metrics = json.load(file)

    return model, metrics


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading champion model...")

    try:
        model, metrics = load_champion()

        state["model"] = model
        state["metrics"] = metrics

        logger.info("Champion loaded successfully")

    except Exception:
        logger.exception("Failed to load champion artifacts")
        raise

    yield

    logger.info("FastAPI shutting down")


app = FastAPI(
    title="PropVal Analytics API",
    description="California Housing Price Prediction Service",
    version="1.0.0",
    lifespan=lifespan
)


def get_model_version():
    return str(
        state["metrics"].get("model_version", "unknown")
    )


def write_audit_log(
    model_version,
    latency_ms,
    prediction=None,
    batch_size=None
):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,
        "latency_ms": latency_ms
    }

    if prediction is not None:
        record["prediction"] = prediction

    if batch_size is not None:
        record["batch_size"] = batch_size

    with open(LOG_PATH, "a") as file:
        file.write(json.dumps(record) + "\n")


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": state["model"] is not None,
        "model_version": get_model_version()
    }


@app.post("/predict")
def predict(
    data: PropertyInput,
    background_tasks: BackgroundTasks
):
    start = time.perf_counter()

    values = [[
        getattr(data, feature)
        for feature in FEATURE_COLUMNS
    ]]

    prediction = float(state["model"].predict(values)[0])

    latency_ms = (time.perf_counter() - start) * 1000

    state["request_count"] += 1

    version = get_model_version()

    background_tasks.add_task(
        write_audit_log,
        version,
        latency_ms,
        prediction,
        None
    )

    return {
        "prediction": prediction,
        "model_version": version,
        "latency_ms": round(latency_ms, 3)
    }


@app.post("/predict/batch")
def predict_batch(
    data: BatchPredictionInput,
    background_tasks: BackgroundTasks
):
    start = time.perf_counter()

    records = [
        [
            getattr(record, feature)
            for feature in FEATURE_COLUMNS
        ]
        for record in data.records
    ]

    predictions = state["model"].predict(records).tolist()

    latency_ms = (time.perf_counter() - start) * 1000

    state["request_count"] += len(records)

    version = get_model_version()

    background_tasks.add_task(
        write_audit_log,
        version,
        latency_ms,
        None,
        len(records)
    )

    return {
        "predictions": predictions,
        "model_version": version,
        "batch_size": len(records),
        "latency_ms": round(latency_ms, 3)
    }


@app.get("/model/info")
def model_info():
    return {
        "model_version": get_model_version(),
        "model_metadata": state["metrics"]
    }


@app.get("/stats")
def stats():
    batch_summary = {}

    if BATCH_STATS_PATH.exists():
        with open(BATCH_STATS_PATH, "r") as file:
            batch_summary = json.load(file)

    return {
        "request_count": state["request_count"],
        "model_version": get_model_version(),
        "batch_summary": batch_summary
    }


@app.post("/model/reload")
def reload_model():
    try:
        model, metrics = load_champion()

        state["model"] = model
        state["metrics"] = metrics

        logger.info(
            "Champion reloaded: %s",
            metrics.get("model_version", "unknown")
        )

        return {
            "status": "success",
            "message": "Champion model reloaded successfully",
            "model_version": get_model_version()
        }

    except Exception as error:
        logger.exception("Champion reload failed")

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )