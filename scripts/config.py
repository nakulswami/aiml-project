"""Central configuration for FraudShield AI.

All paths are built with pathlib so the project runs on Windows, macOS and
Linux.  Model thresholds, risk weights and feature lists live here so they can
be inspected and changed in one place during a viva.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"

MODELS_DIR = BASE_DIR / "models"
LEGACY_MODELS_DIR = MODELS_DIR / "legacy"

OUTPUTS_DIR = BASE_DIR / "outputs"
EDA_DIR = OUTPUTS_DIR / "eda"
EVALUATION_DIR = OUTPUTS_DIR / "evaluation"
VISUALIZATIONS_DIR = OUTPUTS_DIR / "visualizations"
REPORTS_DIR = OUTPUTS_DIR / "reports"

STATIC_DIR = BASE_DIR / "static"
STATIC_IMAGES_DIR = STATIC_DIR / "images"
TEMPLATES_DIR = BASE_DIR / "templates"

INSTANCE_DIR = BASE_DIR / "instance"
DEFAULT_DATABASE_PATH = INSTANCE_DIR / "fraudshield.db"

RAW_DATA_PATH = Path(
    os.environ.get("FRAUDSHIELD_RAW_DATA", RAW_DATA_DIR / "fraud_transactions.csv")
)
SOURCE_METADATA_PATH = RAW_DATA_DIR / "source_metadata.json"
CITY_LOOKUP_PATH = RAW_DATA_DIR / "city_coordinates.json"

CLEANED_DATA_PATH = PROCESSED_DATA_DIR / "transactions_cleaned.csv"
FEATURES_DATA_PATH = PROCESSED_DATA_DIR / "transactions_features.csv"
TRAIN_SPLIT_PATH = SPLITS_DIR / "train.csv"
TEST_SPLIT_PATH = SPLITS_DIR / "test.csv"
SPLIT_METADATA_PATH = SPLITS_DIR / "split_metadata.json"

# ---------------------------------------------------------------------------
# Dataset schema (actual Sparkov public sample)
# ---------------------------------------------------------------------------
TARGET_COLUMN = "is_fraud"
TRANSACTION_ID_COLUMN = "transaction_id"
CUSTOMER_ID_COLUMN = "customer_id"
TIMESTAMP_COLUMN = "timestamp"

REQUIRED_RAW_COLUMNS = [
    TRANSACTION_ID_COLUMN,
    CUSTOMER_ID_COLUMN,
    TIMESTAMP_COLUMN,
    "amount",
    "merchant",
    "merchant_category",
    "city",
    "state",
    "customer_lat",
    "customer_long",
    "merchant_lat",
    "merchant_long",
    "city_population",
    "customer_age",
    "gender",
    TARGET_COLUMN,
]

# Kept in the processed data for reporting/behavioural profiles but never passed
# directly to the classifier as a feature.
NON_FEATURE_COLUMNS = [
    TRANSACTION_ID_COLUMN,
    CUSTOMER_ID_COLUMN,
    TIMESTAMP_COLUMN,
    TARGET_COLUMN,
    "data_origin",
    "merchant",
    "city",
    "customer_lat",
    "customer_long",
    "merchant_lat",
    "merchant_long",
]

# Engineered numeric features.  Historical features use prior transactions only.
NUMERIC_FEATURES = [
    "amount",
    "amount_log",
    "customer_age",
    "city_population",
    "txn_hour",
    "txn_day_of_week",
    "is_weekend",
    "is_night",
    "distance_from_home_km",
    "prior_txn_count",
    "prior_avg_amount",
    "prior_std_amount",
    "amount_deviation_ratio",
    "amount_zscore",
    "amount_deviation_pct",
    "hour_deviation",
    "prior_avg_distance_km",
    "distance_deviation_ratio",
    "merchant_familiarity",
    "city_familiarity",
    "category_familiarity",
    "txn_velocity_24h",
    "hours_since_last_txn",
    "is_new_merchant",
    "is_new_city",
    "is_new_state",
    "is_unusual_hour",
    "has_history",
]

CATEGORICAL_FEATURES = [
    "merchant_category",
    "gender",
    "state",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Values accepted by the API and shown in the dashboard.
MERCHANT_CATEGORY_VALUES = [
    "grocery_pos",
    "shopping_net",
    "misc_net",
    "shopping_pos",
    "gas_transport",
    "kids_pets",
    "misc_pos",
    "entertainment",
    "personal_care",
    "home",
    "food_dining",
    "grocery_net",
    "health_fitness",
    "travel",
    "Other",
]

CATEGORY_DISPLAY_NAMES = {
    "grocery_pos": "Grocery (POS)",
    "shopping_net": "Shopping (online)",
    "misc_net": "Miscellaneous (online)",
    "shopping_pos": "Shopping (POS)",
    "gas_transport": "Gas & transport",
    "kids_pets": "Kids & pets",
    "misc_pos": "Miscellaneous (POS)",
    "entertainment": "Entertainment",
    "personal_care": "Personal care",
    "home": "Home",
    "food_dining": "Food & dining",
    "grocery_net": "Grocery (online)",
    "health_fitness": "Health & fitness",
    "travel": "Travel",
    "Other": "Other",
}

US_STATES = [
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID",
    "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS",
    "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK",
    "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV",
    "WI", "WY", "DC",
]

CATEGORY_VALUES = {
    "merchant_category": MERCHANT_CATEGORY_VALUES,
    "gender": ["F", "M", "Unknown"],
    "state": US_STATES + ["Unknown"],
}

# ---------------------------------------------------------------------------
# Modelling configuration
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
MODEL_DECISION_THRESHOLD = 0.50
ANOMALY_CONTAMINATION = 0.01
N_CLUSTERS = 4

MODEL_NAMES = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
}

# Risk scoring is a transparent heuristic, not a calibrated probability.
# Model output dominates; behavioural and anomaly signals can raise review
# priority without silently overriding the trained classifier.
RISK_WEIGHTS = {
    "model": 0.65,
    "behaviour": 0.25,
    "anomaly": 0.10,
}
RISK_THRESHOLDS = {
    "low": 25,
    "medium": 50,
    "high": 75,
}

MIN_HISTORY_FOR_BEHAVIOUR = 5

# ---------------------------------------------------------------------------
# Presentation metadata
# ---------------------------------------------------------------------------
DATASET_LABEL = "Sparkov public synthetic sample"
DATASET_DISCLAIMER = (
    "This project uses a public synthetic fraud dataset (Sparkov). "
    "It is not real bank data and the model is an academic prototype, "
    "not a production fraud-prevention system."
)


def ensure_directories() -> None:
    """Create every directory the pipeline and application write to."""

    for directory in [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        SPLITS_DIR,
        MODELS_DIR,
        LEGACY_MODELS_DIR,
        EDA_DIR,
        EVALUATION_DIR,
        VISUALIZATIONS_DIR,
        REPORTS_DIR,
        STATIC_IMAGES_DIR,
        INSTANCE_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)
