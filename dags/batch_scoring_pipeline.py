from datetime import datetime
from pathlib import Path
import json
import shutil

import joblib
import numpy as np
import pandas as pd

from airflow.sdk import dag, task, get_current_context

from include.ml.preprocess import FEATURE_COLUMNS


PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_DIR / "data"
ARTIFACT_DIR = PROJECT_DIR / "artifacts"

CHAMPION_MODEL = ARTIFACT_DIR / "champion" / "model.joblib"
CHAMPION_METRICS = ARTIFACT_DIR / "champion" / "metrics.json"

INCOMING_DATA = DATA_DIR / "incoming_scoring.csv"

PREDICTIONS_DIR = ARTIFACT_DIR / "predictions"


@dag(
    dag_id="batch_scoring_pipeline",
    schedule="0 */6 * * *",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args={
        "retries": 2,
    },
    tags=["propval", "batch-scoring", "monitoring"],
)
def batch_scoring_pipeline():

    @task
    def check_inputs_and_model():

        required_files = [
            CHAMPION_MODEL,
            CHAMPION_METRICS,
            INCOMING_DATA,
        ]

        for file_path in required_files:
            if not file_path.exists():
                raise FileNotFoundError(
                    f"Required file missing: {file_path}"
                )

        with open(CHAMPION_METRICS, "r") as file:
            metrics = json.load(file)

        data = pd.read_csv(INCOMING_DATA)

        missing_columns = [
            column
            for column in FEATURE_COLUMNS
            if column not in data.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Incoming data missing columns: {missing_columns}"
            )

        if data[FEATURE_COLUMNS].isnull().any().any():
            raise ValueError(
                "Incoming scoring data contains null values."
            )

        if data.empty:
            raise ValueError("Incoming scoring data is empty.")

        print(f"Incoming records: {len(data)}")
        print(f"Champion version: {metrics['model_version']}")

        return {
            "record_count": int(len(data)),
            "model_version": str(metrics["model_version"]),
        }

    @task
    def run_batch_inference(preflight_result):

        data = pd.read_csv(INCOMING_DATA)

        model = joblib.load(CHAMPION_MODEL)

        predictions = model.predict(data[FEATURE_COLUMNS])

        output = data.copy()
        output["prediction"] = predictions

        PREDICTIONS_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        context = get_current_context()

        run_id = context["run_id"]

        safe_run_id = (
            run_id.replace(":", "_")
            .replace("+", "_")
            .replace("/", "_")
        )

        temporary_path = (
            PREDICTIONS_DIR / f".temporary_{safe_run_id}.csv"
        )

        output.to_csv(temporary_path, index=False)

        print(f"Generated {len(predictions)} predictions.")
        print(f"Model version: {preflight_result['model_version']}")

        return {
            "temporary_path": str(temporary_path),
            "run_id": safe_run_id,
            "model_version": preflight_result["model_version"],
        }

    @task
    def save_batch_predictions(inference_result):

        temporary_path = Path(
            inference_result["temporary_path"]
        )

        context = __import__(
            "airflow.sdk",
            fromlist=["get_current_context"],
        ).get_current_context()

        timestamp = context["logical_date"].strftime(
            "%Y%m%dT%H%M%S"
        )

        output_path = (
            PREDICTIONS_DIR
            / f"batch_{timestamp}_{inference_result['run_id']}.csv"
        )

        shutil.copy2(temporary_path, output_path)
        print(f"Predictions saved to: {output_path}")

        return str(output_path)

    @task
    def compute_monitoring_stats(inference_result):

        temporary_path = Path(
            inference_result["temporary_path"]
        )

        output = pd.read_csv(temporary_path)

        predictions = output["prediction"].to_numpy()

        stats = {
            "record_count": int(len(predictions)),
            "mean_prediction": float(np.mean(predictions)),
            "min_prediction": float(np.min(predictions)),
            "max_prediction": float(np.max(predictions)),
            "extreme_prediction_count": int(
                np.sum(
                    (predictions < 0.5)
                    | (predictions > 5.0)
                )
            ),
            "model_version": inference_result["model_version"],
            "generated_at": datetime.now().astimezone().isoformat(),
        }

        stats_path = ARTIFACT_DIR / "batch_stats.json"

        with open(stats_path, "w") as file:
            json.dump(stats, file, indent=2)

        print("Monitoring statistics:")
        print(json.dumps(stats, indent=2))

        return str(stats_path)

    preflight = check_inputs_and_model()

    inference = run_batch_inference(preflight)

    predictions_file = save_batch_predictions(inference)
    monitoring_file = compute_monitoring_stats(inference)


batch_scoring_pipeline()