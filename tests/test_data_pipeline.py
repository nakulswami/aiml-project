"""Dataset loading, validation and cleaning tests."""

from __future__ import annotations

import pandas as pd
import pytest

from scripts.config import REQUIRED_RAW_COLUMNS, TARGET_COLUMN
from scripts.data_cleaning import clean_data
from scripts.data_loader import (
    DataValidationError,
    load_raw_data,
    validate_raw_data,
)


def test_sample_loads_with_expected_schema(raw_df: pd.DataFrame) -> None:
    assert len(raw_df) == 126_337
    assert raw_df["customer_id"].nunique() == 100
    assert int(raw_df[TARGET_COLUMN].sum()) == 545
    assert set(REQUIRED_RAW_COLUMNS).issubset(raw_df.columns)
    assert raw_df["customer_id"].dtype == "string"


def test_validation_report_matches_committed_sample(raw_df: pd.DataFrame) -> None:
    report = validate_raw_data(raw_df)
    assert report["rows"] == 126_337
    assert report["customer_count"] == 100
    assert report["fraud_count"] == 545
    assert report["target_values"] == [0, 1]
    assert report["duplicate_transaction_ids"] == 0
    assert report["invalid_timestamps"] == 0
    assert report["missing_values"] == {}


def test_validation_rejects_missing_columns(raw_df: pd.DataFrame) -> None:
    broken = raw_df.drop(columns=["amount"])
    with pytest.raises(DataValidationError, match="missing required columns"):
        validate_raw_data(broken)


def test_validation_rejects_bad_target(raw_df: pd.DataFrame) -> None:
    broken = raw_df.head(20).copy()
    broken.loc[broken.index[0], TARGET_COLUMN] = 7
    with pytest.raises(DataValidationError, match="only 0/1"):
        validate_raw_data(broken)


def test_cleaning_keeps_clean_sample_unchanged(raw_df: pd.DataFrame) -> None:
    cleaned, report = clean_data(raw_df, save_report=False)
    assert len(cleaned) == len(raw_df)
    assert report["rows_removed"] == 0
    assert report["invalid_timestamps_removed"] == 0
    assert report["duplicate_transaction_ids_removed"] == 0
    assert cleaned["amount"].gt(0).all()
    assert cleaned[TARGET_COLUMN].isin([0, 1]).all()
    assert cleaned["timestamp"].notna().all()
    assert cleaned["customer_id"].is_monotonic_increasing
    assert not cleaned["merchant"].str.startswith("fraud_").any()


def test_cleaning_repairs_dirty_rows() -> None:
    dirty = pd.DataFrame(
        {
            "transaction_id": ["a", "b", "c", "d"],
            "customer_id": ["1", "1", "2", "2"],
            "timestamp": ["2024-01-01 10:00:00", "not-a-date", "2024-01-02 11:00:00", "2024-01-03 12:00:00"],
            "amount": [10.0, 20.0, -5.0, 30.0],
            "merchant": ["fraud_Shop", "fraud_Bad", "fraud_Neg", "fraud_OK"],
            "merchant_category": ["shopping_net", "unknown_cat", "misc_pos", "travel"],
            "city": ["Austin", "Austin", "Boston", "Boston"],
            "state": ["TX", "TX", "MA", "MA"],
            "customer_lat": [30.0, 30.0, 42.0, 42.0],
            "customer_long": [-97.0, -97.0, -71.0, -71.0],
            "merchant_lat": [30.1, 30.1, 42.1, 42.1],
            "merchant_long": [-97.1, -97.1, -71.1, -71.1],
            "city_population": [1000, 1000, 2000, 2000],
            "customer_age": [30.0, 30.0, 45.0, 45.0],
            "gender": ["F", "F", "M", "M"],
            "is_fraud": [0, 1, 0, 1],
            "data_origin": ["test"] * 4,
        }
    )
    cleaned, report = clean_data(dirty, save_report=False)
    assert len(cleaned) == 2
    assert report["invalid_timestamps_removed"] == 1
    assert report["invalid_or_impossible_amounts_removed"] == 1
    assert cleaned["merchant"].tolist() == ["Shop", "OK"]
    assert cleaned["merchant_category"].tolist() == ["shopping_net", "travel"]


def test_loader_uses_string_identifiers(raw_df: pd.DataFrame) -> None:
    assert raw_df["customer_id"].str.len().min() >= 10
    assert raw_df["transaction_id"].str.len().min() >= 10
