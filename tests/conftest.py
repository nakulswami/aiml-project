"""Shared pytest fixtures for FraudShield AI."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from scripts.config import MODELS_DIR, RAW_DATA_PATH
from scripts.data_cleaning import clean_data
from scripts.data_loader import load_raw_data
from scripts.feature_engineering import engineer_features


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    if not RAW_DATA_PATH.exists():
        pytest.skip("Committed sample CSV is missing.")
    return load_raw_data(RAW_DATA_PATH)


@pytest.fixture(scope="session")
def small_raw(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Three complete customer histories keep feature tests fast but realistic."""

    customers = sorted(raw_df["customer_id"].unique())[:3]
    subset = raw_df[raw_df["customer_id"].isin(customers)].copy()
    return subset.reset_index(drop=True)


@pytest.fixture(scope="session")
def clean_small(small_raw: pd.DataFrame) -> pd.DataFrame:
    cleaned, _ = clean_data(small_raw, save_report=False)
    return cleaned


@pytest.fixture(scope="session")
def engineered_small(clean_small: pd.DataFrame) -> pd.DataFrame:
    return engineer_features(clean_small)


@pytest.fixture(scope="session")
def predictor():
    from scripts.predictor import FraudPredictor

    required = [
        MODELS_DIR / "fraud_pipeline.joblib",
        MODELS_DIR / "preprocessor.joblib",
        MODELS_DIR / "isolation_forest.joblib",
        MODELS_DIR / "customer_profiles.joblib",
    ]
    if not all(path.exists() for path in required):
        pytest.skip("Trained artifacts are missing; run scripts.run_pipeline first.")
    return FraudPredictor()


@pytest.fixture(scope="session")
def sample_transaction(predictor) -> dict:
    customer = predictor.customers()[0]
    return {
        "customer_id": customer["customer_id"],
        "amount": 275.40,
        "timestamp": "2026-01-15T02:20",
        "merchant": "Test Merchant",
        "merchant_category": "shopping_net",
        "city": customer["home_city"],
        "state": customer["home_state"],
        "prior_txns_24h": 2,
    }


@pytest.fixture(scope="session")
def client():
    from app import app

    app.config.update(TESTING=True)
    with app.test_client() as test_client:
        yield test_client
