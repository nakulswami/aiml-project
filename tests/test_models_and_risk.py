"""Risk scoring and saved model artifact tests."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from scripts.config import (
    FEATURE_COLUMNS,
    MODEL_DECISION_THRESHOLD,
    MODELS_DIR,
    REPORTS_DIR,
    RISK_WEIGHTS,
    TEST_SPLIT_PATH,
    TARGET_COLUMN,
)
from scripts.risk_scoring import combine_risk, priority_rank, risk_band


def test_risk_weights_sum_to_one() -> None:
    assert sum(RISK_WEIGHTS.values()) == pytest.approx(1.0)


def test_risk_bands() -> None:
    assert risk_band(10)["label"] == "Low"
    assert risk_band(35)["label"] == "Moderate"
    assert risk_band(60)["label"] == "High"
    assert risk_band(90)["label"] == "Critical"
    assert priority_rank(90) == 4


def test_high_model_probability_cannot_be_low_risk() -> None:
    result = combine_risk(
        fraud_probability=MODEL_DECISION_THRESHOLD,
        behaviour_score=0,
        anomaly_score=0,
        has_behaviour_history=True,
    )
    assert result["score"] >= 60
    assert result["band"] in {"High", "Critical"}
    assert result["escalation"]


def test_low_signals_produce_low_risk() -> None:
    result = combine_risk(
        fraud_probability=0.01,
        behaviour_score=5,
        anomaly_score=10,
        has_behaviour_history=True,
    )
    assert result["score"] < 25
    assert result["band"] == "Low"


def test_missing_history_renormalises_weights() -> None:
    result = combine_risk(
        fraud_probability=0.2,
        behaviour_score=0,
        anomaly_score=50,
        has_behaviour_history=False,
    )
    assert result["weights_used"]["behaviour"] == 0.0
    assert result["weights_used"]["model"] + result["weights_used"]["anomaly"] == pytest.approx(1.0)


def test_saved_artifacts_exist() -> None:
    required = [
        MODELS_DIR / "fraud_pipeline.joblib",
        MODELS_DIR / "preprocessor.joblib",
        MODELS_DIR / "isolation_forest.joblib",
        MODELS_DIR / "anomaly_calibration.joblib",
        MODELS_DIR / "customer_profiles.joblib",
        REPORTS_DIR / "model_metrics.json",
        REPORTS_DIR / "feature_importance.json",
    ]
    missing = [str(path) for path in required if not path.exists()]
    assert not missing, f"Missing artifacts: {missing}"


def test_saved_model_probabilities_are_valid() -> None:
    if not TEST_SPLIT_PATH.exists():
        pytest.skip("Test split is missing.")
    model = joblib.load(MODELS_DIR / "fraud_pipeline.joblib")
    test_df = pd.read_csv(TEST_SPLIT_PATH, nrows=40)
    probabilities = model.predict_proba(test_df[FEATURE_COLUMNS])[:, 1]
    assert probabilities.shape == (40,)
    assert np.isfinite(probabilities).all()
    assert probabilities.min() >= 0.0
    assert probabilities.max() <= 1.0


def test_evaluation_report_is_internally_consistent() -> None:
    path = REPORTS_DIR / "model_metrics.json"
    if not path.exists():
        pytest.skip("Evaluation report is missing.")
    with path.open("r", encoding="utf-8") as handle:
        report = json.load(handle)
    assert report["test_fraud"] == 109
    assert report["test_rows"] == 25_268
    for model in report["models"].values():
        matrix = model["confusion_matrix"]
        assert (
            matrix["true_negative"]
            + matrix["false_positive"]
            + matrix["false_negative"]
            + matrix["true_positive"]
            == report["test_rows"]
        )
    best = report["models"][report["best_model_key"]]
    assert best["f1"] > 0.5
    assert best["recall"] > 0.5
    assert best["roc_auc"] > 0.8
