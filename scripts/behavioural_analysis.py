"""Customer behavioural profiling and deviation analysis.

The profiles are built from the **training split only**.  For each incoming
transaction the engine compares amount, time, merchant, city/state, distance
from home and recent velocity with that customer's historical baseline.

This is an interpretable rule-based layer, not a second fraud classifier.  Its
output is a behavioural deviation score that supplements the trained model.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from scripts.config import (
    MIN_HISTORY_FOR_BEHAVIOUR,
    MODELS_DIR,
    REPORTS_DIR,
    TARGET_COLUMN,
    TIMESTAMP_COLUMN,
)
from scripts.feature_engineering import haversine_km

BEHAVIOUR_WEIGHTS = {
    "amount": 0.30,
    "hour": 0.15,
    "location": 0.20,
    "distance": 0.15,
    "merchant": 0.10,
    "velocity": 0.05,
    "category": 0.05,
}


def _share_dict(values: pd.Series, limit: int | None = None) -> dict[str, float]:
    counts = values.astype(str).value_counts(normalize=True)
    if limit:
        counts = counts.head(limit)
    return {str(key): round(float(value), 4) for key, value in counts.items()}


def _mode_or_default(values: pd.Series, default: Any) -> Any:
    values = values.dropna()
    if values.empty:
        return default
    return values.mode().iloc[0]


def build_customer_profiles(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Build one behavioural baseline per customer from historical rows."""

    profiles: dict[str, dict[str, Any]] = {}
    for customer_id, group in df.groupby("customer_id", sort=False):
        group = group.sort_values(TIMESTAMP_COLUMN)
        amounts = group["amount"].astype(float)
        hours = group["txn_hour"].astype(float)
        distances = group["distance_from_home_km"].astype(float)
        first_seen = pd.to_datetime(group[TIMESTAMP_COLUMN].min())
        last_seen = pd.to_datetime(group[TIMESTAMP_COLUMN].max())
        span_days = max(1.0, (last_seen - first_seen).total_seconds() / 86400.0)

        profile: dict[str, Any] = {
            "customer_id": str(customer_id),
            "transaction_count": int(len(group)),
            "avg_amount": round(float(amounts.mean()), 2),
            "std_amount": round(float(amounts.std(ddof=1)) if len(group) > 1 else 0.0, 2),
            "median_amount": round(float(amounts.median()), 2),
            "p10_amount": round(float(amounts.quantile(0.10)), 2),
            "p90_amount": round(float(amounts.quantile(0.90)), 2),
            "p99_amount": round(float(amounts.quantile(0.99)), 2),
            "max_amount": round(float(amounts.max()), 2),
            "avg_hour": round(float(hours.mean()), 2),
            "std_hour": round(float(hours.std(ddof=1)) if len(group) > 1 else 0.0, 2),
            "typical_hour_start": int(hours.quantile(0.10)),
            "typical_hour_end": int(hours.quantile(0.90)),
            "night_share": round(float((group["is_night"] == 1).mean()), 4),
            "home_city": str(_mode_or_default(group["city"], "Unknown City")),
            "home_state": str(_mode_or_default(group["state"], "Unknown")),
            "home_lat": float(_mode_or_default(group["customer_lat"], np.nan)),
            "home_long": float(_mode_or_default(group["customer_long"], np.nan)),
            "avg_distance_km": round(
                float(distances.mean()) if distances.notna().any() else 0.0, 2
            ),
            "p95_distance_km": round(
                float(distances.quantile(0.95)) if distances.notna().any() else 0.0,
                2,
            ),
            "merchants": _share_dict(group["merchant"], limit=30),
            "cities": _share_dict(group["city"], limit=20),
            "states": _share_dict(group["state"]),
            "categories": _share_dict(group["merchant_category"]),
            "avg_txns_per_day": round(float(len(group) / span_days), 3),
            "max_txns_24h": int(
                max(1, int(group["txn_velocity_24h"].max()) + 1)
            ),
            "first_seen": first_seen.isoformat(),
            "last_seen": last_seen.isoformat(),
            "gender": str(_mode_or_default(group["gender"], "Unknown")),
            "customer_age": round(float(_mode_or_default(group["customer_age"], 35.0)), 1),
            "city_population": int(_mode_or_default(group["city_population"], 10000)),
        }
        profiles[str(customer_id)] = profile
    return profiles


def _indicator(
    code: str,
    label: str,
    severity: float,
    detail: str,
) -> dict[str, Any]:
    return {
        "code": code,
        "label": label,
        "severity": round(float(np.clip(severity, 0, 100)), 1),
        "weight": BEHAVIOUR_WEIGHTS[code],
        "detail": detail,
    }


def analyze_behaviour(
    transaction: dict[str, Any],
    profile: dict[str, Any] | None,
    prior_txns_24h: float | None = None,
) -> dict[str, Any]:
    """Compare one transaction with a customer's baseline.

    Returns a score in 0-100, a list of understandable indicators and a note
    explaining when there is not enough history for a reliable comparison.
    """

    if not profile or int(profile.get("transaction_count", 0)) < MIN_HISTORY_FOR_BEHAVIOUR:
        return {
            "has_history": False,
            "score": 0.0,
            "indicators": [],
            "note": (
                "Not enough historical transactions for a reliable behavioural "
                "comparison. The model and anomaly signals are still used."
            ),
        }

    amount = float(transaction["amount"])
    timestamp = pd.Timestamp(transaction["timestamp"])
    hour = int(timestamp.hour)
    merchant = str(transaction.get("merchant") or "Unknown Merchant")
    category = str(transaction.get("merchant_category") or "Other")
    city = str(transaction.get("city") or "Unknown City")
    state = str(transaction.get("state") or "Unknown")
    merchant_lat = transaction.get("merchant_lat")
    merchant_long = transaction.get("merchant_long")
    home_lat = profile.get("home_lat")
    home_long = profile.get("home_long")

    distance = (
        float(haversine_km(home_lat, home_long, merchant_lat, merchant_long))
        if all(
            value is not None and not pd.isna(value)
            for value in [home_lat, home_long, merchant_lat, merchant_long]
        )
        else np.nan
    )

    indicators: list[dict[str, Any]] = []

    # Amount deviation
    avg_amount = float(profile["avg_amount"])
    std_amount = float(profile["std_amount"])
    amount_ratio = amount / (avg_amount + 1.0)
    amount_z = (
        (amount - avg_amount) / std_amount
        if std_amount > 0
        else 0.0
    )
    if (
        amount_ratio >= 2.5
        or amount_z >= 3.0
        or amount > float(profile["p99_amount"])
    ):
        severity = max((amount_ratio - 1.0) * 18.0, amount_z * 14.0)
        indicators.append(
            _indicator(
                "amount",
                "Unusually high transaction amount",
                severity,
                f"${amount:,.2f} is {amount_ratio:.1f}x the customer's average "
                f"of ${avg_amount:,.2f} (z-score {amount_z:.1f}).",
            )
        )

    # Time-of-day deviation
    avg_hour = float(profile["avg_hour"])
    raw_hour_gap = abs(hour - avg_hour)
    hour_gap = min(raw_hour_gap, 24.0 - raw_hour_gap)
    outside_window = not (
        int(profile["typical_hour_start"]) <= hour <= int(profile["typical_hour_end"])
    )
    night_share = float(profile.get("night_share", 0.0))
    if (outside_window and hour_gap >= 2.5) or (
        (hour >= 22 or hour <= 3) and night_share < 0.10
    ):
        severity = hour_gap / 6.0 * 90.0
        if hour >= 22 or hour <= 3:
            severity += 10.0
        indicators.append(
            _indicator(
                "hour",
                "Unusual transaction time",
                severity,
                f"{timestamp.strftime('%H:%M')} is {hour_gap:.1f} hours away from "
                f"the customer's average hour ({avg_hour:.1f}:00); typical window "
                f"is {profile['typical_hour_start']}:00-{profile['typical_hour_end']}:00.",
            )
        )

    # Merchant familiarity
    merchant_share = float(profile.get("merchants", {}).get(merchant, 0.0))
    if merchant_share == 0.0:
        indicators.append(
            _indicator(
                "merchant",
                "Unfamiliar merchant",
                45.0,
                f"'{merchant}' has not appeared in this customer's historical transactions.",
            )
        )

    # Location familiarity
    city_share = float(profile.get("cities", {}).get(city, 0.0))
    state_share = float(profile.get("states", {}).get(state, 0.0))
    if city_share == 0.0 or state_share == 0.0:
        severity = 85.0 if (city_share == 0.0 and state_share == 0.0) else 65.0
        indicators.append(
            _indicator(
                "location",
                "Unfamiliar transaction location",
                severity,
                f"'{city}, {state}' is outside the customer's usual locations "
                f"(home: {profile['home_city']}, {profile['home_state']}).",
            )
        )

    # Distance from home
    p95_distance = float(profile.get("p95_distance_km", 0.0))
    if np.isfinite(distance) and (
        distance > max(2.0 * p95_distance, 500.0)
        or (p95_distance > 0 and distance / p95_distance >= 3.0)
    ):
        severity = min(100.0, distance / max(p95_distance, 1.0) * 25.0)
        indicators.append(
            _indicator(
                "distance",
                "Transaction far from home",
                severity,
                f"The merchant is {distance:,.1f} km from the customer's usual "
                f"location; the historical 95th percentile is {p95_distance:,.1f} km.",
            )
        )

    # Category familiarity
    category_share = float(profile.get("categories", {}).get(category, 0.0))
    if category_share == 0.0:
        indicators.append(
            _indicator(
                "category",
                "Unusual merchant category",
                30.0,
                f"'{category}' has not appeared in this customer's history.",
            )
        )

    # Velocity
    if prior_txns_24h is None:
        prior_txns_24h = float(profile.get("avg_txns_per_day", 0.0))
    velocity_limit = max(
        float(profile.get("max_txns_24h", 1)),
        3.0 * float(profile.get("avg_txns_per_day", 1.0)),
        5.0,
    )
    if float(prior_txns_24h) > velocity_limit:
        severity = min(100.0, float(prior_txns_24h) / velocity_limit * 50.0)
        indicators.append(
            _indicator(
                "velocity",
                "Unusual transaction frequency",
                severity,
                f"{int(prior_txns_24h)} prior transactions in 24 hours; the "
                f"customer's historical maximum is about {profile.get('max_txns_24h')}.",
            )
        )

    indicators.sort(key=lambda item: item["severity"], reverse=True)
    if indicators:
        total_weight = sum(item["weight"] for item in indicators)
        score = sum(item["weight"] * item["severity"] for item in indicators) / total_weight
    else:
        score = 0.0

    return {
        "has_history": True,
        "score": round(float(np.clip(score, 0, 100)), 1),
        "indicators": indicators,
        "note": (
            "Behavioural deviations are interpretable signals, not proof of fraud. "
            "They are combined with the model and anomaly score in the risk panel."
        ),
    }


def summarize_behaviour(
    test_df: pd.DataFrame,
    profiles: dict[str, dict[str, Any]],
    output_path: Path = REPORTS_DIR / "behavioural_summary.json",
) -> dict[str, Any]:
    """Describe how often behavioural indicators fire on the test set."""

    indicator_counts: Counter[str] = Counter()
    indicator_counts_fraud: Counter[str] = Counter()
    scores: list[float] = []
    scores_fraud: list[float] = []
    has_history_count = 0
    customer_scores: dict[str, dict[str, Any]] = {}

    for row in test_df.itertuples(index=False):
        customer_id = str(getattr(row, "customer_id"))
        profile = profiles.get(customer_id)
        transaction = {
            "amount": float(getattr(row, "amount")),
            "timestamp": getattr(row, "timestamp"),
            "merchant": getattr(row, "merchant"),
            "merchant_category": getattr(row, "merchant_category"),
            "city": getattr(row, "city"),
            "state": getattr(row, "state"),
            "merchant_lat": getattr(row, "merchant_lat"),
            "merchant_long": getattr(row, "merchant_long"),
        }
        result = analyze_behaviour(
            transaction,
            profile,
            prior_txns_24h=float(getattr(row, "txn_velocity_24h")),
        )
        scores.append(result["score"])
        if result["has_history"]:
            has_history_count += 1
        if int(getattr(row, TARGET_COLUMN)) == 1:
            scores_fraud.append(result["score"])
            for indicator in result["indicators"]:
                indicator_counts_fraud[indicator["code"]] += 1
        for indicator in result["indicators"]:
            indicator_counts[indicator["code"]] += 1

        accumulator = customer_scores.setdefault(
            customer_id,
            {
                "scores": [],
                "transactions": 0,
                "frauds": 0,
                "amounts": [],
            },
        )
        accumulator["scores"].append(result["score"])
        accumulator["transactions"] += 1
        accumulator["amounts"].append(float(getattr(row, "amount")))
        accumulator["frauds"] += int(getattr(row, TARGET_COLUMN))

    customer_rows = []
    for customer_id, accumulator in customer_scores.items():
        profile = profiles.get(customer_id, {})
        customer_rows.append(
            {
                "customer_id": customer_id,
                "test_transactions": accumulator["transactions"],
                "test_frauds": accumulator["frauds"],
                "mean_behaviour_score": round(
                    float(np.mean(accumulator["scores"])), 1
                ),
                "max_behaviour_score": round(
                    float(np.max(accumulator["scores"])), 1
                ),
                "avg_test_amount": round(
                    float(np.mean(accumulator["amounts"])), 2
                ),
                "profile_transactions": profile.get("transaction_count"),
                "avg_amount": profile.get("avg_amount"),
                "home_city": profile.get("home_city"),
                "home_state": profile.get("home_state"),
                "avg_hour": profile.get("avg_hour"),
            }
        )
    customer_rows.sort(
        key=lambda item: (item["mean_behaviour_score"], item["test_frauds"]),
        reverse=True,
    )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_rows": int(len(test_df)),
        "rows_with_history": int(has_history_count),
        "mean_behaviour_score": round(float(np.mean(scores)), 2) if scores else 0.0,
        "mean_behaviour_score_fraud": round(float(np.mean(scores_fraud)), 2)
        if scores_fraud
        else 0.0,
        "indicator_frequency_all": dict(indicator_counts.most_common()),
        "indicator_frequency_fraud": dict(indicator_counts_fraud.most_common()),
        "customer_scores": customer_rows,
        "interpretation": (
            "Counts are descriptive. A behavioural indicator is a review signal, "
            "not a fraud label."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary


def save_profiles(
    profiles: dict[str, dict[str, Any]],
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(profiles, models_dir / "customer_profiles.joblib")
    with (reports_dir / "customer_profiles.json").open("w", encoding="utf-8") as handle:
        json.dump(profiles, handle, indent=2)


def load_profiles(path: Path = MODELS_DIR / "customer_profiles.joblib") -> dict[str, dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Customer profiles not found: {path}. Run the pipeline first."
        )
    return joblib.load(path)
