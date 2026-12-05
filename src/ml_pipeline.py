"""Shared data loading, preprocessing, training and serialization utilities."""
from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Optional

import boto3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DEFAULT_BUCKET = "mlops26-course-bucket"
DEFAULT_KEY = "prepared/listings.csv"
DEFAULT_ENDPOINT = "https://storage.yandexcloud.net"
DEFAULT_REGION = "ru-central1"
DEFAULT_TARGET = "price"


def load_data_from_s3(
    bucket: Optional[str] = None,
    key: Optional[str] = None,
    endpoint_url: Optional[str] = None,
    region_name: Optional[str] = None,
) -> pd.DataFrame:
    """Read CSV directly from S3-compatible storage; credentials come from env."""
    bucket = bucket or os.getenv("S3_BUCKET", DEFAULT_BUCKET)
    key = key or os.getenv("S3_KEY", DEFAULT_KEY)
    endpoint_url = endpoint_url or os.getenv("S3_ENDPOINT_URL", DEFAULT_ENDPOINT)
    region_name = region_name or os.getenv("AWS_DEFAULT_REGION", DEFAULT_REGION)

    session = boto3.session.Session()
    client = session.client(
        "s3",
        endpoint_url=endpoint_url,
        region_name=region_name,
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    )
    response = client.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(response["Body"])


def _numeric_target(series: pd.Series) -> pd.Series:
    """Handle numeric values and common currency-formatted price strings."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = (
        series.astype(str)
        .str.replace(r"[$,£€\s]", "", regex=True)
        .str.replace(r"[^0-9.\-]", "", regex=True)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def prepare_features(
    data: pd.DataFrame, target_column: str = DEFAULT_TARGET
) -> tuple[pd.DataFrame, pd.Series]:
    """Split target from features and remove rows without a valid target."""
    if target_column not in data.columns:
        raise ValueError(
            f"Target column '{target_column}' not found. "
            f"Available columns: {list(data.columns)}. "
            "Set TARGET_COLUMN to the correct target field."
        )

    frame = data.copy()
    y = _numeric_target(frame.pop(target_column))
    valid = y.notna() & np.isfinite(y)
    X = frame.loc[valid].copy()
    y = y.loc[valid].astype(float)

    # Remove columns that are entirely empty or are identifiers/free-form text
    # with almost one unique value per row. These are poor default tabular features.
    X = X.drop(columns=["listing_id"], errors="ignore")

    if X.shape[1] == 0:
        raise ValueError("No usable feature columns remain after cleaning.")
    return X, y


def build_pipeline(X: pd.DataFrame, random_state: int = 42) -> Pipeline:
    """Build a leakage-safe preprocessing + regression pipeline."""
    numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=10)),
        ]
    )

    transformers = []
    if numeric_features:
        transformers.append(("numeric", numeric_pipeline, numeric_features))
    if categorical_features:
        transformers.append(("categorical", categorical_pipeline, categorical_features))

    preprocessing = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    model = RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessing),
            ("model", model),
        ]
    )


def train_and_evaluate(
    data: pd.DataFrame,
    target_column: str = DEFAULT_TARGET,
    test_size: float = 0.2,
    random_state: int = 42,
):
    X, y = prepare_features(data, target_column)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    pipeline = build_pipeline(X_train, random_state=random_state)
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "features": int(X_train.shape[1]),
    }
    return pipeline, metrics, X_test, y_test, predictions


def save_pipeline(pipeline: Pipeline, path: str | Path = "artifacts/model.pkl") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(pipeline, file, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load_pipeline(path: str | Path = "artifacts/model.pkl") -> Pipeline:
    with Path(path).open("rb") as file:
        return pickle.load(file)
