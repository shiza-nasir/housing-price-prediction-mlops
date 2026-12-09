from datetime import datetime
from pathlib import Path
import json
import shutil

import pandas as pd

from airflow.sdk import dag, task
from airflow.utils.trigger_rule import TriggerRule

from include.ml.preprocess import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    validate_dataframe,
)
from include.ml.train import train_model
from include.ml.evaluate import evaluate_model


PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_DIR / "data"
ARTIFACT_DIR = PROJECT_DIR / "artifacts"

CHAMPION_DIR = ARTIFACT_DIR / "champion"
CANDIDATE_DIR = ARTIFACT_DIR / "candidates"
ARCHIVE_DIR = ARTIFACT_DIR / "archive"

EVAL_PATH = DATA_DIR / "eval_holdout.csv"


@dag(
    dag_id="retrain_and_promote_pipeline",
    schedule="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args={
        "retries": 2,
    },
    tags=["propval", "retraining", "promotion"],
)
def retrain_and_promote_pipeline():

    @task
    def merge_and_validate_data():

        baseline_path = DATA_DIR / "baseline_train.csv"
        new_batch_path = DATA_DIR / "new_batch.csv"

        baseline = pd.read_csv(baseline_path)
        new_batch = pd.read_csv(new_batch_path)

        combined = pd.concat(
            [baseline, new_batch],
            ignore_index=True,
        )

        expected_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

        missing_columns = [
            column
            for column in expected_columns
            if column not in combined.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns: {missing_columns}"
            )

        combined = combined[expected_columns]

        if combined.isnull().any().any():
            raise ValueError(
                "Training data contains null values."
            )

        validate_dataframe(combined, require_target=True)

        output_path = DATA_DIR / "combined_training.csv"

        combined.to_csv(output_path, index=False)

        print(f"Baseline rows: {len(baseline)}")
        print(f"New batch rows: {len(new_batch)}")
        print(f"Combined rows: {len(combined)}")
        print(f"Saved combined data: {output_path}")

        return str(output_path)

    @task
    def train_random_forest(training_path):

        model_path = CANDIDATE_DIR / "random_forest.joblib"

        CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)

        train_model(
            data_path=training_path,
            output_path=str(model_path),
            model_name="random_forest",
            random_state=42,
        )

        return str(model_path)

    @task
    def train_hist_gradient(training_path):

        model_path = CANDIDATE_DIR / "hist_gb.joblib"

        CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)

        train_model(
            data_path=training_path,
            output_path=str(model_path),
            model_name="hist_gb",
            random_state=42,
        )

        return str(model_path)

    @task
    def evaluate_random_forest(model_path):

        metrics_path = CANDIDATE_DIR / "random_forest_metrics.json"

        evaluate_model(
            model_path=model_path,
            eval_path=str(EVAL_PATH),
            metrics_path=str(metrics_path),
            model_version="candidate",
            model_family="RandomForestRegressor",
            random_state=42,
        )

        with open(metrics_path, "r") as file:
            metrics = json.load(file)

        return {
            "model_family": "RandomForestRegressor",
            "model_path": model_path,
            "metrics_path": str(metrics_path),
            "rmse": metrics["rmse"],
            "mae": metrics["mae"],
            "r2": metrics["r2"],
        }

    @task
    def evaluate_hist_gradient(model_path):

        metrics_path = CANDIDATE_DIR / "hist_gb_metrics.json"

        evaluate_model(
            model_path=model_path,
            eval_path=str(EVAL_PATH),
            metrics_path=str(metrics_path),
            model_version="candidate",
            model_family="HistGradientBoostingRegressor",
            random_state=42,
        )

        with open(metrics_path, "r") as file:
            metrics = json.load(file)

        return {
            "model_family": "HistGradientBoostingRegressor",
            "model_path": model_path,
            "metrics_path": str(metrics_path),
            "rmse": metrics["rmse"],
            "mae": metrics["mae"],
            "r2": metrics["r2"],
        }

    @task.branch
    def choose_promotion(rf_result, hist_result):

        champion_metrics_path = CHAMPION_DIR / "metrics.json"

        with open(champion_metrics_path, "r") as file:
            champion_metrics = json.load(file)

        champion_r2 = float(champion_metrics["r2"])

        candidates = [rf_result, hist_result]

        best_candidate = max(
            candidates,
            key=lambda item: item["r2"],
        )

        challenger_r2 = float(best_candidate["r2"])

        improvement = challenger_r2 - champion_r2

        print(f"Current champion R2: {champion_r2}")
        print(f"Best challenger R2: {challenger_r2}")
        print(f"R2 improvement: {improvement}")

        if challenger_r2 >= 0.78 and improvement >= 0.005:
            print("Promotion conditions satisfied.")
            return "promote_challenger"

        print("Promotion conditions not satisfied.")
        return "keep_current_champion"

    @task
    def promote_challenger(rf_result, hist_result):

        candidates = [rf_result, hist_result]

        best_candidate = max(
            candidates,
            key=lambda item: item["r2"],
        )

        champion_model = CHAMPION_DIR / "model.joblib"
        champion_metrics = CHAMPION_DIR / "metrics.json"

        with open(champion_metrics, "r") as file:
            old_metrics = json.load(file)

        old_version = str(old_metrics["model_version"])

        version_parts = old_version.split(".")
        version_parts[-1] = str(int(version_parts[-1]) + 1)

        new_version = ".".join(version_parts)

        archive_folder = ARCHIVE_DIR / f"v{old_version}"
        archive_folder.mkdir(parents=True, exist_ok=True)

        shutil.copy2(
            champion_model,
            archive_folder / "model.joblib",
        )

        shutil.copy2(
            champion_metrics,
            archive_folder / "metrics.json",
        )

        shutil.copy2(
            best_candidate["model_path"],
            champion_model,
        )

        with open(
            best_candidate["metrics_path"],
            "r",
        ) as file:
            new_metrics = json.load(file)

        new_metrics["model_version"] = new_version
        new_metrics["model_family"] = best_candidate["model_family"]

        with open(champion_metrics, "w") as file:
            json.dump(new_metrics, file, indent=2)

        print(f"Promoted: {best_candidate['model_family']}")
        print(f"New champion version: {new_version}")

        return {
            "decision": "promoted",
            "model_family": best_candidate["model_family"],
            "model_version": new_version,
            "r2": best_candidate["r2"],
        }

    @task
    def keep_current_champion():

        print(
            "No challenger passed both promotion thresholds. "
            "Existing champion remains unchanged."
        )

        return {
            "decision": "kept",
            "reason": "Promotion thresholds not satisfied.",
        }

    @task(trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS)
    def log_pipeline_summary():

        from airflow.sdk import get_current_context

        context = get_current_context()
        ti = context["ti"]

        promote_result = ti.xcom_pull(
            task_ids="promote_challenger"
        )

        keep_result = ti.xcom_pull(
            task_ids="keep_current_champion"
        )

        result = promote_result or keep_result

        print("========== PIPELINE SUMMARY ==========")
        print(json.dumps(result, indent=2))
        print("=======================================")

    training_path = merge_and_validate_data()

    rf_model = train_random_forest(training_path)
    hist_model = train_hist_gradient(training_path)

    rf_result = evaluate_random_forest(rf_model)
    hist_result = evaluate_hist_gradient(hist_model)

    decision = choose_promotion(rf_result, hist_result)

    promoted = promote_challenger(rf_result, hist_result)
    kept = keep_current_champion()

    decision >> [promoted, kept]

    summary = log_pipeline_summary()

    [promoted, kept] >> summary


retrain_and_promote_pipeline()