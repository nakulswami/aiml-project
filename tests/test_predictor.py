"""Inference API tests for the saved model and predictor wrapper."""

from __future__ import annotations

import pytest

from scripts.predictor import PredictionError


def test_predictor_returns_all_signal_layers(predictor, sample_transaction) -> None:
    result = predictor.predict(sample_transaction)
    assert result["prediction"]["fraud_probability"] >= 0
    assert result["prediction"]["fraud_probability"] <= 1
    assert result["prediction"]["decision_threshold"] == 0.5
    assert 0 <= result["risk"]["score"] <= 100
    assert result["risk"]["band"] in {"Low", "Moderate", "High", "Critical"}
    assert result["behaviour"]["has_history"] is True
    assert 0 <= result["anomaly"]["score"] <= 100
    assert len(result["explanation"]["top_contributions"]) <= 6
    assert result["customer"]["transaction_count"] > 0
    assert result["transaction"]["customer_id"] == sample_transaction["customer_id"]


def test_predictor_accepts_new_customer_without_history(predictor) -> None:
    transaction = {
        "customer_id": "9999999999999999",
        "amount": 85.0,
        "timestamp": "2026-03-01T12:00",
        "merchant": "Corner Shop",
        "merchant_category": "grocery_pos",
        "city": "Austin",
        "state": "TX",
        "customer_lat": 30.2672,
        "customer_long": -97.7431,
        "merchant_lat": 30.2672,
        "merchant_long": -97.7431,
        "customer_age": 34,
        "gender": "F",
    }
    result = predictor.predict(transaction)
    assert result["behaviour"]["has_history"] is False
    assert result["customer"] is None
    assert result["prediction"]["fraud_probability"] >= 0


def test_predictor_rejects_invalid_new_customer_age(predictor) -> None:
    transaction = {
        "customer_id": "9999999999999999",
        "amount": 85.0,
        "timestamp": "2026-03-01T12:00",
        "merchant": "Corner Shop",
        "merchant_category": "grocery_pos",
        "city": "Austin",
        "state": "TX",
        "customer_age": 12,
    }
    with pytest.raises(PredictionError, match="customer_age"):
        predictor.predict(transaction)


def test_predictor_rejects_invalid_amount(predictor, sample_transaction) -> None:
    broken = dict(sample_transaction, amount=0)
    with pytest.raises(PredictionError, match="amount"):
        predictor.predict(broken)


def test_predictor_rejects_missing_customer(predictor, sample_transaction) -> None:
    broken = dict(sample_transaction)
    broken.pop("customer_id")
    with pytest.raises(PredictionError, match="customer_id"):
        predictor.predict(broken)


def test_predictor_rejects_missing_location(predictor, sample_transaction) -> None:
    broken = dict(sample_transaction, city="", state="")
    broken["customer_id"] = "9999999999999999"
    with pytest.raises(PredictionError, match="city and state"):
        predictor.predict(broken)


def test_model_info_contains_dataset_and_metrics(predictor) -> None:
    info = predictor.model_info()
    assert info["best_model_name"]
    assert info["features"] == 31
    assert info["train_rows"] > 0
    assert info["dataset"]["source_is_synthetic"] is True
    assert info["dataset"]["sampled_rows"] == 126_337
    assert info["test_metrics"]
