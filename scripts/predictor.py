"""Single-transaction inference for the web application and batch scoring.

The predictor reuses exactly the same feature engineering, preprocessor,
customer profiles and anomaly calibration as the offline pipeline.  No separate
"demo" logic exists, so what the dashboard shows is what the saved model does.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from scripts.anomaly_detection import normalize_anomaly_score
from scripts.behavioural_analysis import analyze_behaviour
from scripts.config import (
    CITY_LOOKUP_PATH,
    FEATURE_COLUMNS,
    MODEL_DECISION_THRESHOLD,
    MODELS_DIR,
    REPORTS_DIR,
)
from scripts.explainability import explain_prediction, load_background_values
from scripts.feature_engineering import build_inference_features
from scripts.risk_scoring import combine_risk


class PredictionError(ValueError):
    """Raised when a transaction cannot be scored."""


def _load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _to_float(value: Any, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise PredictionError(f"{field} must be a number.") from exc
    if not np.isfinite(number):
        raise PredictionError(f"{field} must be a finite number.")
    return number


class FraudPredictor:
    """Loads saved artifacts once and scores transactions on demand."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = models_dir
        self.pipeline_path = models_dir / "fraud_pipeline.joblib"
        if not self.pipeline_path.exists():
            raise FileNotFoundError(
                "Trained model not found. Run the pipeline first: "
                "`python -m scripts.run_pipeline`."
            )

        self.pipeline = joblib.load(self.pipeline_path)
        self.preprocessor = joblib.load(models_dir / "preprocessor.joblib")
        self.anomaly_model = joblib.load(models_dir / "isolation_forest.joblib")
        self.anomaly_calibration = joblib.load(
            models_dir / "anomaly_calibration.joblib"
        )
        self.profiles: dict[str, dict[str, Any]] = joblib.load(
            models_dir / "customer_profiles.joblib"
        )
        self.background = load_background_values(
            models_dir / "explanation_background.json"
        )
        self.model_metadata = _load_json(models_dir / "model_metadata.json", {})
        self.city_lookup = _load_json(CITY_LOOKUP_PATH, {})
        self.source_metadata = _load_json(
            Path(__file__).resolve().parents[1] / "data" / "raw" / "source_metadata.json",
            {},
        )

    # ------------------------------------------------------------------
    # Public helpers used by the Flask app
    # ------------------------------------------------------------------
    def customers(self) -> list[dict[str, Any]]:
        """Customer profiles formatted for a select box."""

        rows = []
        for customer_id, profile in sorted(self.profiles.items()):
            rows.append(
                {
                    "customer_id": customer_id,
                    "home_city": profile.get("home_city"),
                    "home_state": profile.get("home_state"),
                    "transactions": profile.get("transaction_count"),
                    "avg_amount": profile.get("avg_amount"),
                    "gender": profile.get("gender"),
                    "age": profile.get("customer_age"),
                }
            )
        return rows

    def cities(self) -> list[dict[str, Any]]:
        return [
            {"city": key.split(", ")[0], "state": key.split(", ")[1], **value}
            for key, value in sorted(self.city_lookup.items())
        ]

    def model_info(self) -> dict[str, Any]:
        selection = _load_json(self.models_dir / "model_selection.json", {})
        metrics = _load_json(REPORTS_DIR / "model_metrics.json", {})
        return {
            "best_model_key": self.model_metadata.get("best_model_key"),
            "best_model_name": self.model_metadata.get("best_model_name"),
            "selection_basis": self.model_metadata.get("selection_basis"),
            "decision_threshold": MODEL_DECISION_THRESHOLD,
            "train_rows": self.model_metadata.get("train_rows"),
            "train_fraud": self.model_metadata.get("train_fraud"),
            "features": len(FEATURE_COLUMNS),
            "cv_results": selection.get("cv_results", {}),
            "test_metrics": metrics.get("models", {}),
            "test_rows": metrics.get("test_rows"),
            "test_fraud": metrics.get("test_fraud"),
            "dataset": self.source_metadata,
        }

    # ------------------------------------------------------------------
    # Validation and normalisation
    # ------------------------------------------------------------------
    def _normalise(self, transaction: dict[str, Any]) -> dict[str, Any]:
        customer_id = str(transaction.get("customer_id") or "").strip()
        if not customer_id:
            raise PredictionError("customer_id is required.")
        profile = self.profiles.get(customer_id)

        amount = _to_float(transaction.get("amount"), "amount")
        if amount <= 0 or amount > 1_000_000:
            raise PredictionError("amount must be greater than 0 and at most 1,000,000.")

        timestamp_value = transaction.get("timestamp") or datetime.now().isoformat()
        try:
            timestamp = pd.Timestamp(timestamp_value)
        except (TypeError, ValueError) as exc:
            raise PredictionError("timestamp is not a valid date/time.") from exc
        if pd.isna(timestamp):
            raise PredictionError("timestamp is not a valid date/time.")

        city = str(transaction.get("city") or (profile or {}).get("home_city") or "").strip()
        state = str(transaction.get("state") or (profile or {}).get("home_state") or "").strip()
        if not city or not state:
            raise PredictionError("city and state are required.")

        merchant = str(transaction.get("merchant") or "Unknown Merchant").strip()
        category = str(transaction.get("merchant_category") or "Other").strip()

        city_info = self.city_lookup.get(f"{city}, {state}", {})
        merchant_lat = transaction.get("merchant_lat")
        merchant_long = transaction.get("merchant_long")
        if merchant_lat in (None, "") and city_info:
            merchant_lat = city_info.get("merchant_lat")
        if merchant_long in (None, "") and city_info:
            merchant_long = city_info.get("merchant_long")

        city_population = transaction.get("city_population")
        if city_population in (None, "") and city_info:
            city_population = city_info.get("city_population")

        customer_age = transaction.get("customer_age")
        if customer_age in (None, ""):
            customer_age = profile.get("customer_age") if profile else None
        else:
            customer_age = _to_float(customer_age, "customer_age")
            if not 18 <= customer_age <= 100:
                raise PredictionError("customer_age must be between 18 and 100.")

        gender = str(
            transaction.get("gender") or (profile or {}).get("gender") or "Unknown"
        ).strip().upper()
        if gender not in {"F", "M"}:
            gender = "Unknown"

        customer_lat = transaction.get("customer_lat")
        customer_long = transaction.get("customer_long")
        if customer_lat in (None, "") and profile:
            customer_lat = profile.get("home_lat")
        if customer_long in (None, "") and profile:
            customer_long = profile.get("home_long")

        prior_txns_24h = transaction.get("prior_txns_24h")
        if prior_txns_24h in (None, ""):
            prior_txns_24h = None
        else:
            prior_txns_24h = _to_float(prior_txns_24h, "prior_txns_24h")
            if prior_txns_24h < 0:
                raise PredictionError("prior_txns_24h cannot be negative.")

        return {
            "customer_id": customer_id,
            "timestamp": timestamp,
            "amount": amount,
            "merchant": merchant,
            "merchant_category": category,
            "city": city,
            "state": state,
            "customer_lat": customer_lat,
            "customer_long": customer_long,
            "merchant_lat": merchant_lat,
            "merchant_long": merchant_long,
            "city_population": city_population,
            "customer_age": customer_age,
            "gender": gender,
            "prior_txns_24h": prior_txns_24h,
            "profile": profile,
        }

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------
    def predict(
        self,
        transaction: dict[str, Any],
        include_explanation: bool = True,
    ) -> dict[str, Any]:
        normalised = self._normalise(transaction)
        profile = normalised.pop("profile")
        prior_txns_24h = normalised.pop("prior_txns_24h")

        features = build_inference_features(
            normalised,
            profile,
            prior_txns_24h=prior_txns_24h,
        )
        probability = float(self.pipeline.predict_proba(features)[0, 1])

        transformed = self.preprocessor.transform(features)
        raw_anomaly = float(-self.anomaly_model.score_samples(transformed)[0])
        anomaly_percentile = normalize_anomaly_score(
            raw_anomaly, self.anomaly_calibration
        )
        anomaly_flag = bool(self.anomaly_model.predict(transformed)[0] == -1)

        behaviour = analyze_behaviour(
            normalised,
            profile,
            prior_txns_24h=prior_txns_24h,
        )
        risk = combine_risk(
            fraud_probability=probability,
            behaviour_score=behaviour["score"],
            anomaly_score=anomaly_percentile,
            has_behaviour_history=behaviour["has_history"],
        )

        explanation = (
            explain_prediction(self.pipeline, features, self.background)
            if include_explanation
            else {}
        )

        customer_summary = None
        if profile:
            customer_summary = {
                "customer_id": profile["customer_id"],
                "transaction_count": profile["transaction_count"],
                "avg_amount": profile["avg_amount"],
                "median_amount": profile["median_amount"],
                "p99_amount": profile["p99_amount"],
                "avg_hour": profile["avg_hour"],
                "typical_hour_start": profile["typical_hour_start"],
                "typical_hour_end": profile["typical_hour_end"],
                "home_city": profile["home_city"],
                "home_state": profile["home_state"],
                "avg_distance_km": profile["avg_distance_km"],
                "last_seen": profile["last_seen"],
            }

        return {
            "customer_type": "new" if profile is None else "existing",
            "transaction": {
                **{
                    key: value
                    for key, value in normalised.items()
                    if key
                    in {
                        "customer_id",
                        "amount",
                        "merchant",
                        "merchant_category",
                        "city",
                        "state",
                        "gender",
                        "customer_age",
                    }
                },
                "timestamp": normalised["timestamp"].isoformat(),
            },
            "customer": customer_summary,
            "prediction": {
                "fraud_probability": round(probability, 6),
                "predicted_fraud": bool(probability >= MODEL_DECISION_THRESHOLD),
                "decision_threshold": MODEL_DECISION_THRESHOLD,
                "model_name": self.model_metadata.get("best_model_name", "Fraud model"),
            },
            "behaviour": behaviour,
            "anomaly": {
                "score": round(anomaly_percentile, 1),
                "flagged": anomaly_flag,
                "raw_score": round(raw_anomaly, 6),
                "note": (
                    "Isolation Forest percentile against the training "
                    "distribution; higher means more unusual."
                ),
            },
            "risk": risk,
            "explanation": explanation,
            "disclaimer": (
                "Academic prototype trained on a public synthetic dataset. "
                "Not a production fraud decision."
            ),
        }

    def predict_batch(self, transactions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [self.predict(item, include_explanation=False) for item in transactions]

    def score_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score a dataframe that already contains engineered features."""

        missing = [column for column in FEATURE_COLUMNS if column not in df.columns]
        if missing:
            raise PredictionError(
                "Missing feature columns: " + ", ".join(missing)
            )
        probabilities = self.pipeline.predict_proba(df[FEATURE_COLUMNS])[:, 1]
        result = df.copy()
        result["fraud_probability"] = probabilities
        result["predicted_fraud"] = (
            probabilities >= MODEL_DECISION_THRESHOLD
        ).astype(int)
        return result
