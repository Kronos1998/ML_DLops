"""Batch training entry point used by the Docker train service."""
import json
import os
from pathlib import Path

from src.ml_pipeline import load_data_from_s3, save_pipeline, train_and_evaluate

TARGET_COLUMN = os.getenv("TARGET_COLUMN", "price")
MODEL_PATH = os.getenv("MODEL_PATH", "/models/model.pkl")


def main():
    print("Reading training data from S3...")
    data = load_data_from_s3()
    print(f"Loaded dataset: {data.shape[0]} rows x {data.shape[1]} columns")

    pipeline, metrics, *_ = train_and_evaluate(data, target_column=TARGET_COLUMN)
    model_path = save_pipeline(pipeline, MODEL_PATH)

    metrics_path = Path(MODEL_PATH).with_name("metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Evaluation:")
    print(json.dumps(metrics, indent=2))
    print(f"Pipeline saved to: {model_path}")


if __name__ == "__main__":
    main()
