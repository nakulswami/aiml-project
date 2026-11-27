"""Feature engineering, leakage control and splitting tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.behavioural_analysis import analyze_behaviour, build_customer_profiles
from scripts.config import FEATURE_COLUMNS, TARGET_COLUMN
from scripts.data_splitting import split_data
from scripts.feature_engineering import (
    build_inference_features,
    engineer_features,
    feature_summary,
    haversine_km,
)


def test_haversine_known_distance() -> None:
    distance = haversine_km(0.0, 0.0, 0.0, 1.0)
    assert 111.0 < float(distance) < 111.5


def test_first_transaction_has_no_prior_history(engineered_small: pd.DataFrame) -> None:
    first_rows = (
        engineered_small.sort_values(["customer_id", "timestamp"])
        .groupby("customer_id", as_index=False)
        .head(1)
    )
    assert (first_rows["prior_txn_count"] == 0).all()
    assert (first_rows["has_history"] == 0).all()
    assert first_rows["prior_avg_amount"].isna().all()


def test_history_features_use_prior_rows_only(engineered_small: pd.DataFrame) -> None:
    """The row at position t must never contribute to its own prior average."""

    for _, group in engineered_small.groupby("customer_id"):
        group = group.sort_values("timestamp").reset_index(drop=True)
        if len(group) < 3:
            continue
        assert group.loc[1, "prior_txn_count"] == 1
        assert group.loc[1, "prior_avg_amount"] == pytest.approx(
            group.loc[0, "amount"], rel=1e-9
        )
        assert group.loc[2, "prior_txn_count"] == 2
        assert group.loc[2, "prior_avg_amount"] == pytest.approx(
            group.loc[:1, "amount"].mean(), rel=1e-9
        )
        assert group.loc[2, "amount_deviation_ratio"] == pytest.approx(
            group.loc[2, "amount"] / (group.loc[:1, "amount"].mean() + 1.0),
            rel=1e-9,
        )


def test_no_future_transaction_contributes_to_velocity(
    engineered_small: pd.DataFrame,
) -> None:
    for _, group in engineered_small.groupby("customer_id"):
        group = group.sort_values("timestamp").reset_index(drop=True)
        assert group.loc[0, "txn_velocity_24h"] == 0
        assert group["txn_velocity_24h"].ge(0).all()
        assert group["hours_since_last_txn"].iloc[1:].ge(0).all()


def test_target_is_not_a_feature() -> None:
    assert TARGET_COLUMN not in FEATURE_COLUMNS
    for leaked in [
        "transaction_id",
        "customer_id",
        "timestamp",
        "merchant",
        "city",
        "customer_lat",
        "customer_long",
        "merchant_lat",
        "merchant_long",
    ]:
        assert leaked not in FEATURE_COLUMNS


def test_feature_summary_counts(engineered_small: pd.DataFrame) -> None:
    summary = feature_summary(engineered_small)
    assert summary["total_features"] == 31
    assert summary["numeric_features"] == 28
    assert summary["categorical_features"] == 3
    assert summary["rows_with_prior_history"] > 0


def test_inference_features_match_training_schema(
    engineered_small: pd.DataFrame,
) -> None:
    profiles = build_customer_profiles(engineered_small)
    customer_id = next(iter(profiles))
    profile = profiles[customer_id]
    transaction = {
        "customer_id": customer_id,
        "amount": 180.0,
        "timestamp": "2026-02-01T02:15",
        "merchant": "Brand New Merchant",
        "merchant_category": "travel",
        "city": profile["home_city"],
        "state": profile["home_state"],
        "merchant_lat": profile["home_lat"] + 0.5,
        "merchant_long": profile["home_long"] + 0.5,
    }
    features = build_inference_features(transaction, profile)
    assert list(features.columns) == FEATURE_COLUMNS
    assert len(features) == 1
    assert features.loc[0, "prior_txn_count"] == profile["transaction_count"]
    assert features.loc[0, "has_history"] == 1
    assert features.loc[0, "is_night"] == 1
    assert features.loc[0, "amount"] == 180.0


def test_behaviour_flags_unusual_transaction(engineered_small: pd.DataFrame) -> None:
    profiles = build_customer_profiles(engineered_small)
    customer_id = next(iter(profiles))
    profile = profiles[customer_id]
    transaction = {
        "amount": max(profile["max_amount"] * 4, 2000.0),
        "timestamp": "2026-02-01T03:00",
        "merchant": "Completely New Merchant",
        "merchant_category": "travel",
        "city": "Unknown City",
        "state": "Unknown",
        "merchant_lat": profile["home_lat"] + 5,
        "merchant_long": profile["home_long"] + 5,
    }
    result = analyze_behaviour(transaction, profile)
    assert result["has_history"] is True
    assert result["score"] > 0
    codes = {indicator["code"] for indicator in result["indicators"]}
    assert "amount" in codes
    assert "location" in codes


def test_behaviour_without_profile_is_explicit() -> None:
    result = analyze_behaviour(
        {
            "amount": 100.0,
            "timestamp": "2026-02-01T12:00",
            "merchant": "Shop",
            "merchant_category": "home",
            "city": "Austin",
            "state": "TX",
        },
        None,
    )
    assert result["has_history"] is False
    assert result["score"] == 0.0
    assert "Not enough historical" in result["note"]


def test_stratified_split_has_no_transaction_overlap(
    engineered_small: pd.DataFrame,
) -> None:
    train, test, metadata = split_data(engineered_small, save=False)
    assert len(train) + len(test) == len(engineered_small)
    assert set(train["transaction_id"]).isdisjoint(set(test["transaction_id"]))
    assert metadata["stratified"] is True
    assert metadata["test_rows"] == len(test)
    assert abs(metadata["train_fraud_rate"] - metadata["test_fraud_rate"]) < 0.02
    assert TARGET_COLUMN in train.columns and TARGET_COLUMN in test.columns
