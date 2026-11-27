"""Feature engineering for FraudShield AI.

Historical features are calculated from **prior transactions only**.  For row
*t* the expanding statistics use rows 0..t-1 for that customer, never row *t*
itself and never future rows.  The same logic is reused for a single incoming
transaction in the web application.

The selected public Sparkov dataset has customer card numbers, timestamps,
amounts, merchant names/categories, customer and merchant coordinates, city
population, age and gender.  It does not contain device or payment-method
fields, so the behavioural engine uses the signals that genuinely exist.
"""

from __future__ import annotations

from collections import Counter, deque
from typing import Any

import numpy as np
import pandas as pd

from scripts.config import (
    CUSTOMER_ID_COLUMN,
    FEATURE_COLUMNS,
    TIMESTAMP_COLUMN,
    TRANSACTION_ID_COLUMN,
)


def haversine_km(
    lat1: Any,
    lon1: Any,
    lat2: Any,
    lon2: Any,
) -> Any:
    """Great-circle distance in kilometres, vectorised over numpy/pandas."""

    lat1 = np.radians(np.asarray(lat1, dtype=float))
    lon1 = np.radians(np.asarray(lon1, dtype=float))
    lat2 = np.radians(np.asarray(lat2, dtype=float))
    lon2 = np.radians(np.asarray(lon2, dtype=float))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add temporal, geographic and prior-only behavioural features."""

    work = df.copy()
    work[TIMESTAMP_COLUMN] = pd.to_datetime(work[TIMESTAMP_COLUMN], errors="raise")
    work = work.sort_values(
        [CUSTOMER_ID_COLUMN, TIMESTAMP_COLUMN, TRANSACTION_ID_COLUMN]
    ).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Calendar and static transaction features
    # ------------------------------------------------------------------
    work["txn_hour"] = work[TIMESTAMP_COLUMN].dt.hour.astype(int)
    work["txn_day_of_week"] = work[TIMESTAMP_COLUMN].dt.day_of_week.astype(int)
    work["txn_day"] = work[TIMESTAMP_COLUMN].dt.day.astype(int)
    work["txn_month"] = work[TIMESTAMP_COLUMN].dt.month.astype(int)
    work["is_weekend"] = (work["txn_day_of_week"] >= 5).astype(int)
    work["is_night"] = (
        (work["txn_hour"] >= 22) | (work["txn_hour"] <= 3)
    ).astype(int)
    work["amount_log"] = np.log1p(work["amount"].astype(float))
    work["distance_from_home_km"] = haversine_km(
        work["customer_lat"],
        work["customer_long"],
        work["merchant_lat"],
        work["merchant_long"],
    )

    n_rows = len(work)
    prior_count = np.zeros(n_rows, dtype=float)
    prior_avg_amount = np.full(n_rows, np.nan, dtype=float)
    prior_std_amount = np.full(n_rows, np.nan, dtype=float)
    prior_avg_hour = np.full(n_rows, np.nan, dtype=float)
    prior_std_hour = np.full(n_rows, np.nan, dtype=float)
    amount_deviation_ratio = np.full(n_rows, np.nan, dtype=float)
    amount_zscore = np.full(n_rows, np.nan, dtype=float)
    amount_deviation_pct = np.full(n_rows, np.nan, dtype=float)
    hour_deviation = np.full(n_rows, np.nan, dtype=float)
    prior_avg_distance = np.full(n_rows, np.nan, dtype=float)
    distance_deviation_ratio = np.full(n_rows, np.nan, dtype=float)
    merchant_familiarity = np.full(n_rows, np.nan, dtype=float)
    city_familiarity = np.full(n_rows, np.nan, dtype=float)
    category_familiarity = np.full(n_rows, np.nan, dtype=float)
    txn_velocity_24h = np.zeros(n_rows, dtype=float)
    hours_since_last_txn = np.full(n_rows, np.nan, dtype=float)
    is_new_merchant = np.zeros(n_rows, dtype=int)
    is_new_city = np.zeros(n_rows, dtype=int)
    is_new_state = np.zeros(n_rows, dtype=int)
    is_unusual_hour = np.zeros(n_rows, dtype=int)
    has_history = np.zeros(n_rows, dtype=int)

    amounts = work["amount"].to_numpy(dtype=float)
    hours = work["txn_hour"].to_numpy(dtype=float)
    distances = work["distance_from_home_km"].to_numpy(dtype=float)
    merchants = work["merchant"].astype(str).to_numpy()
    cities = work["city"].astype(str).to_numpy()
    states = work["state"].astype(str).to_numpy()
    categories = work["merchant_category"].astype(str).to_numpy()
    timestamps = work[TIMESTAMP_COLUMN].to_numpy()

    for _, group in work.groupby(CUSTOMER_ID_COLUMN, sort=False):
        indices = group.index.to_numpy()
        seen_merchants: Counter[str] = Counter()
        seen_cities: Counter[str] = Counter()
        seen_states: Counter[str] = Counter()
        seen_categories: Counter[str] = Counter()
        recent_timestamps: deque[np.datetime64] = deque()
        last_timestamp: np.datetime64 | None = None

        for position, row_index in enumerate(indices):
            history_size = position
            prior_count[row_index] = history_size

            if history_size > 0:
                previous_amounts = amounts[indices[:position]]
                previous_hours = hours[indices[:position]]
                previous_distances = distances[indices[:position]]
                avg_amount = float(np.mean(previous_amounts))
                std_amount = (
                    float(np.std(previous_amounts, ddof=1))
                    if history_size > 1
                    else np.nan
                )
                avg_hour = float(np.mean(previous_hours))
                std_hour = (
                    float(np.std(previous_hours, ddof=1))
                    if history_size > 1
                    else np.nan
                )
                prior_avg_amount[row_index] = avg_amount
                prior_std_amount[row_index] = std_amount
                prior_avg_hour[row_index] = avg_hour
                prior_std_hour[row_index] = std_hour

                current_amount = amounts[row_index]
                amount_deviation_ratio[row_index] = current_amount / (avg_amount + 1.0)
                amount_deviation_pct[row_index] = (
                    (current_amount - avg_amount) / avg_amount * 100.0
                    if avg_amount > 0
                    else np.nan
                )
                if std_amount and not np.isnan(std_amount) and std_amount > 0:
                    amount_zscore[row_index] = (
                        current_amount - avg_amount
                    ) / std_amount

                raw_hour_difference = abs(hours[row_index] - avg_hour)
                circular_difference = min(
                    raw_hour_difference, 24.0 - raw_hour_difference
                )
                hour_deviation[row_index] = circular_difference
                if (
                    history_size >= 3
                    and not np.isnan(std_hour)
                    and circular_difference > 2.0 * max(std_hour, 1.0)
                ):
                    is_unusual_hour[row_index] = 1

                if np.isfinite(previous_distances).any():
                    avg_distance = float(np.nanmean(previous_distances))
                    prior_avg_distance[row_index] = avg_distance
                    if np.isfinite(distances[row_index]) and avg_distance >= 0:
                        distance_deviation_ratio[row_index] = (
                            distances[row_index] / (avg_distance + 1.0)
                        )

                merchant_familiarity[row_index] = (
                    seen_merchants[merchants[row_index]] / history_size
                )
                city_familiarity[row_index] = (
                    seen_cities[cities[row_index]] / history_size
                )
                category_familiarity[row_index] = (
                    seen_categories[categories[row_index]] / history_size
                )
                is_new_merchant[row_index] = int(
                    merchants[row_index] not in seen_merchants
                )
                is_new_city[row_index] = int(cities[row_index] not in seen_cities)
                is_new_state[row_index] = int(
                    states[row_index] not in seen_states
                )
                has_history[row_index] = 1

            current_timestamp = timestamps[row_index]
            while (
                recent_timestamps
                and current_timestamp - recent_timestamps[0]
                > np.timedelta64(24, "h")
            ):
                recent_timestamps.popleft()
            txn_velocity_24h[row_index] = len(recent_timestamps)

            if last_timestamp is not None:
                hours_since_last_txn[row_index] = (
                    current_timestamp - last_timestamp
                ) / np.timedelta64(1, "h")

            seen_merchants[merchants[row_index]] += 1
            seen_cities[cities[row_index]] += 1
            seen_states[states[row_index]] += 1
            seen_categories[categories[row_index]] += 1
            recent_timestamps.append(current_timestamp)
            last_timestamp = current_timestamp

    work["prior_txn_count"] = prior_count
    work["prior_avg_amount"] = prior_avg_amount
    work["prior_std_amount"] = prior_std_amount
    work["prior_avg_hour"] = prior_avg_hour
    work["prior_std_hour"] = prior_std_hour
    work["amount_deviation_ratio"] = amount_deviation_ratio
    work["amount_zscore"] = amount_zscore
    work["amount_deviation_pct"] = amount_deviation_pct
    work["hour_deviation"] = hour_deviation
    work["prior_avg_distance_km"] = prior_avg_distance
    work["distance_deviation_ratio"] = distance_deviation_ratio
    work["merchant_familiarity"] = merchant_familiarity
    work["city_familiarity"] = city_familiarity
    work["category_familiarity"] = category_familiarity
    work["txn_velocity_24h"] = txn_velocity_24h
    work["hours_since_last_txn"] = hours_since_last_txn
    work["is_new_merchant"] = is_new_merchant
    work["is_new_city"] = is_new_city
    work["is_new_state"] = is_new_state
    work["is_unusual_hour"] = is_unusual_hour
    work["has_history"] = has_history

    return work


def build_inference_features(
    transaction: dict[str, Any],
    profile: dict[str, Any] | None,
    prior_txns_24h: float | None = None,
) -> pd.DataFrame:
    """Build one model feature row for an incoming transaction.

    ``profile`` is a customer behavioural profile built from historical
    training transactions.  If it is ``None`` the transaction is treated as a
    new customer and history-dependent values stay missing for the pipeline's
    imputer.
    """

    timestamp = pd.Timestamp(transaction["timestamp"])
    hour = int(timestamp.hour)
    day_of_week = int(timestamp.day_of_week)
    amount = float(transaction["amount"])
    merchant = str(transaction.get("merchant") or "Unknown Merchant")
    city = str(transaction.get("city") or "Unknown City")
    state = str(transaction.get("state") or "Unknown")
    category = str(transaction.get("merchant_category") or "Other")

    customer_lat = transaction.get("customer_lat")
    customer_long = transaction.get("customer_long")
    merchant_lat = transaction.get("merchant_lat")
    merchant_long = transaction.get("merchant_long")
    if profile:
        customer_lat = profile.get("home_lat", customer_lat)
        customer_long = profile.get("home_long", customer_long)
    distance = (
        float(haversine_km(customer_lat, customer_long, merchant_lat, merchant_long))
        if all(
            value is not None and not pd.isna(value)
            for value in [customer_lat, customer_long, merchant_lat, merchant_long]
        )
        else np.nan
    )

    has_profile = bool(profile and profile.get("transaction_count", 0) > 0)
    prior_count = float(profile["transaction_count"]) if has_profile else 0.0
    avg_amount = float(profile["avg_amount"]) if has_profile else np.nan
    std_amount = float(profile["std_amount"]) if has_profile else np.nan
    avg_hour = float(profile["avg_hour"]) if has_profile else np.nan
    std_hour = float(profile["std_hour"]) if has_profile else np.nan
    avg_distance = (
        float(profile.get("avg_distance_km", np.nan)) if has_profile else np.nan
    )

    if has_profile:
        amount_ratio = amount / (avg_amount + 1.0)
        amount_pct = (
            (amount - avg_amount) / avg_amount * 100.0 if avg_amount > 0 else np.nan
        )
        amount_z = (
            (amount - avg_amount) / std_amount
            if std_amount and not np.isnan(std_amount) and std_amount > 0
            else np.nan
        )
        raw_hour_difference = abs(hour - avg_hour)
        hour_gap = min(raw_hour_difference, 24.0 - raw_hour_difference)
        unusual_hour = int(
            prior_count >= 3
            and not np.isnan(std_hour)
            and hour_gap > 2.0 * max(std_hour, 1.0)
        )
        merchants = profile.get("merchants", {})
        cities = profile.get("cities", {})
        states = profile.get("states", {})
        categories = profile.get("categories", {})
        merchant_share = float(merchants.get(merchant, 0.0))
        city_share = float(cities.get(city, 0.0))
        category_share = float(categories.get(category, 0.0))
        new_merchant = int(merchant not in merchants)
        new_city = int(city not in cities)
        new_state = int(state not in states)
        distance_ratio = (
            distance / (avg_distance + 1.0)
            if np.isfinite(distance) and np.isfinite(avg_distance)
            else np.nan
        )
        velocity = (
            float(prior_txns_24h)
            if prior_txns_24h is not None
            else float(profile.get("avg_txns_per_day", 0.0))
        )
        last_seen = profile.get("last_seen")
        if last_seen:
            hours_since = max(
                0.0,
                (timestamp - pd.Timestamp(last_seen)) / pd.Timedelta(hours=1),
            )
        else:
            hours_since = np.nan
    else:
        amount_ratio = np.nan
        amount_pct = np.nan
        amount_z = np.nan
        hour_gap = np.nan
        unusual_hour = 0
        merchant_share = np.nan
        city_share = np.nan
        category_share = np.nan
        new_merchant = 0
        new_city = 0
        new_state = 0
        distance_ratio = np.nan
        velocity = 0.0
        hours_since = np.nan

    row = {
        "amount": amount,
        "amount_log": float(np.log1p(amount)),
        "customer_age": float(
            transaction.get("customer_age")
            or (profile.get("customer_age") if profile else 35)
        ),
        "city_population": float(
            transaction.get("city_population")
            or (profile.get("city_population") if profile else 10000)
        ),
        "txn_hour": hour,
        "txn_day_of_week": day_of_week,
        "is_weekend": int(day_of_week >= 5),
        "is_night": int(hour >= 22 or hour <= 3),
        "distance_from_home_km": distance,
        "prior_txn_count": prior_count,
        "prior_avg_amount": avg_amount,
        "prior_std_amount": std_amount,
        "amount_deviation_ratio": amount_ratio,
        "amount_zscore": amount_z,
        "amount_deviation_pct": amount_pct,
        "hour_deviation": hour_gap,
        "prior_avg_distance_km": avg_distance,
        "distance_deviation_ratio": distance_ratio,
        "merchant_familiarity": merchant_share,
        "city_familiarity": city_share,
        "category_familiarity": category_share,
        "txn_velocity_24h": velocity,
        "hours_since_last_txn": hours_since,
        "is_new_merchant": new_merchant,
        "is_new_city": new_city,
        "is_new_state": new_state,
        "is_unusual_hour": unusual_hour,
        "has_history": int(has_profile),
        "merchant_category": category,
        "gender": str(
            transaction.get("gender")
            or (profile.get("gender") if profile else "Unknown")
        ),
        "state": state,
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def feature_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Return feature coverage information for reports."""

    return {
        "feature_columns": FEATURE_COLUMNS,
        "total_features": len(FEATURE_COLUMNS),
        "numeric_features": 28,
        "categorical_features": 3,
        "customers_with_history": int(
            (df.groupby(CUSTOMER_ID_COLUMN).size() > 1).sum()
        ),
        "rows_with_prior_history": int((df["prior_txn_count"] > 0).sum()),
        "rows_without_prior_history": int((df["prior_txn_count"] == 0).sum()),
        "new_merchant_events": int(df["is_new_merchant"].sum()),
        "new_city_events": int(df["is_new_city"].sum()),
        "unusual_hour_events": int(df["is_unusual_hour"].sum()),
        "night_transactions": int(df["is_night"].sum()),
    }
