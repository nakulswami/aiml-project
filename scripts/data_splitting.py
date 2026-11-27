"""Reproducible stratified train/test splitting."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from scripts.config import (
    FEATURE_COLUMNS,
    RANDOM_STATE,
    SPLIT_METADATA_PATH,
    SPLITS_DIR,
    TARGET_COLUMN,
    TEST_SIZE,
    TEST_SPLIT_PATH,
    TRAIN_SPLIT_PATH,
)


def split_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    save: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split the engineered dataset into stratified train and test sets.

    The test set is created once and is never used to fit preprocessors, tune
    models or select the winning model.  Model selection uses cross-validation
    on the training set only.
    """

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' is missing.")

    missing_features = [column for column in FEATURE_COLUMNS if column not in df.columns]
    if missing_features:
        raise ValueError(
            "Cannot split data because engineered features are missing: "
            + ", ".join(missing_features)
        )

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[TARGET_COLUMN],
    )
    train_df = train_df.sort_values(["customer_id", "timestamp"]).reset_index(drop=True)
    test_df = test_df.sort_values(["customer_id", "timestamp"]).reset_index(drop=True)

    metadata: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": random_state,
        "test_size": test_size,
        "stratified": True,
        "target_column": TARGET_COLUMN,
        "feature_columns": FEATURE_COLUMNS,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_fraud": int(train_df[TARGET_COLUMN].sum()),
        "test_fraud": int(test_df[TARGET_COLUMN].sum()),
        "train_fraud_rate": float(train_df[TARGET_COLUMN].mean()),
        "test_fraud_rate": float(test_df[TARGET_COLUMN].mean()),
        "train_customers": int(train_df["customer_id"].nunique()),
        "test_customers": int(test_df["customer_id"].nunique()),
        "selection_policy": (
            "The test set is held out for final evaluation only. "
            "The deployed model is selected using cross-validation on the training set."
        ),
    }

    if save:
        SPLITS_DIR.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(TRAIN_SPLIT_PATH, index=False)
        test_df.to_csv(TEST_SPLIT_PATH, index=False)
        with SPLIT_METADATA_PATH.open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)

    return train_df, test_df, metadata


def load_splits(
    train_path: Path = TRAIN_SPLIT_PATH,
    test_path: Path = TEST_SPLIT_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load saved train/test splits and parse timestamps."""

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Train/test splits were not found. Run the pipeline first: "
            "`python scripts/run_pipeline.py`."
        )
    train_df = pd.read_csv(train_path, parse_dates=["timestamp"])
    test_df = pd.read_csv(test_path, parse_dates=["timestamp"])
    return train_df, test_df
