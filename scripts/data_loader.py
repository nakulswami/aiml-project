"""Dataset loading and validation for FraudShield AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from scripts.config import (
    CITY_LOOKUP_PATH,
    CUSTOMER_ID_COLUMN,
    RAW_DATA_PATH,
    REQUIRED_RAW_COLUMNS,
    SOURCE_METADATA_PATH,
    TARGET_COLUMN,
    TIMESTAMP_COLUMN,
    TRANSACTION_ID_COLUMN,
)


class DataValidationError(ValueError):
    """Raised when the dataset cannot be used by the pipeline."""


def load_raw_data(path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the curated Sparkov sample without silently changing values.

    Identifiers and categorical columns are read as text so large card numbers
    never become scientific notation.  Timestamps stay as strings so the
    cleaning stage can count invalid values explicitly.
    """

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. "
            "See data/raw/README.md for the public source and the "
            "`python -m scripts.prepare_dataset` command."
        )

    df = pd.read_csv(
        path,
        dtype={
            CUSTOMER_ID_COLUMN: "string",
            TRANSACTION_ID_COLUMN: "string",
            "merchant": "string",
            "merchant_category": "string",
            "city": "string",
            "state": "string",
            "gender": "string",
            "data_origin": "string",
        },
    )
    df.columns = [str(column).strip() for column in df.columns]
    return df


def validate_raw_data(
    df: pd.DataFrame,
    path: Path | str | None = None,
) -> dict[str, Any]:
    """Validate the minimum schema and return a JSON-serialisable report."""

    if df.empty:
        raise DataValidationError("The dataset is empty.")

    missing_columns = [
        column for column in REQUIRED_RAW_COLUMNS if column not in df.columns
    ]
    if missing_columns:
        raise DataValidationError(
            "The dataset is missing required columns: " + ", ".join(missing_columns)
        )

    if df[TRANSACTION_ID_COLUMN].isna().all():
        raise DataValidationError("transaction_id is entirely missing.")
    if df[CUSTOMER_ID_COLUMN].isna().all():
        raise DataValidationError("customer_id is entirely missing.")
    if df[TARGET_COLUMN].isna().all():
        raise DataValidationError("The target column is entirely missing.")

    target = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    target_values = sorted(target.dropna().unique().tolist())
    unexpected_targets = [value for value in target_values if value not in (0, 1)]
    if unexpected_targets:
        raise DataValidationError(
            f"Target column must contain only 0/1 values; found {unexpected_targets}."
        )

    timestamps = pd.to_datetime(df[TIMESTAMP_COLUMN], errors="coerce")
    missing_values = {
        column: int(count)
        for column, count in df.isna().sum().items()
        if int(count) > 0
    }

    report: dict[str, Any] = {
        "path": str(path or RAW_DATA_PATH),
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "dtypes": {column: str(dtype) for column, dtype in df.dtypes.items()},
        "customer_count": int(df[CUSTOMER_ID_COLUMN].nunique(dropna=True)),
        "duplicate_transaction_ids": int(
            df[TRANSACTION_ID_COLUMN].duplicated().sum()
        ),
        "missing_values": missing_values,
        "target_values": [int(value) for value in target_values],
        "fraud_count": int((target == 1).sum()),
        "legitimate_count": int((target == 0).sum()),
        "fraud_rate": float((target == 1).mean()),
        "timestamp_min": str(timestamps.min()),
        "timestamp_max": str(timestamps.max()),
        "invalid_timestamps": int(timestamps.isna().sum()),
        "merchant_categories": sorted(
            str(value) for value in df["merchant_category"].dropna().unique()
        ),
        "states": sorted(str(value) for value in df["state"].dropna().unique()),
        "has_customer_history": bool(
            df[CUSTOMER_ID_COLUMN].nunique(dropna=True) > 0
            and len(df) > df[CUSTOMER_ID_COLUMN].nunique(dropna=True)
        ),
        "sample_records": json.loads(df.head(3).to_json(orient="records")),
    }
    return report


def describe_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Return compact dataset facts used by the UI and reports."""

    target = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    timestamps = pd.to_datetime(df[TIMESTAMP_COLUMN], errors="coerce")
    return {
        "label": "Sparkov public synthetic sample",
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "customers": int(df[CUSTOMER_ID_COLUMN].nunique()),
        "fraud_count": int((target == 1).sum()),
        "legitimate_count": int((target == 0).sum()),
        "fraud_rate": float((target == 1).mean()),
        "date_min": str(timestamps.min()),
        "date_max": str(timestamps.max()),
        "merchant_categories": sorted(
            str(value) for value in df["merchant_category"].dropna().unique()
        ),
        "states": int(df["state"].nunique()),
        "cities": int(df["city"].nunique()),
        "data_origin": sorted(
            str(value) for value in df.get("data_origin", pd.Series(["unknown"])).dropna().unique()
        ),
    }


def load_source_metadata() -> dict[str, Any]:
    """Load provenance information written by scripts/prepare_dataset.py."""

    if not SOURCE_METADATA_PATH.exists():
        return {}
    with SOURCE_METADATA_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_city_lookup() -> dict[str, dict[str, Any]]:
    """Load city -> merchant coordinates/population used by the web form."""

    if not CITY_LOOKUP_PATH.exists():
        return {}
    with CITY_LOOKUP_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)
