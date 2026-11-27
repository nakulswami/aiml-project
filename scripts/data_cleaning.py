"""Data cleaning with an auditable report.

The public Sparkov sample is already clean, but this module still validates and
repairs the issues that can appear when the CSV is replaced with another
snapshot.  Every action is counted so the decisions are visible in
``outputs/reports/data_cleaning_report.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.config import (
    CATEGORY_VALUES,
    CUSTOMER_ID_COLUMN,
    MERCHANT_CATEGORY_VALUES,
    REPORTS_DIR,
    TARGET_COLUMN,
    TIMESTAMP_COLUMN,
    TRANSACTION_ID_COLUMN,
)


def _clean_text(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype("string")
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    return cleaned.mask(cleaned == "", pd.NA)


def _as_identifier(series: pd.Series) -> pd.Series:
    """Normalise an identifier to a clean string without a trailing .0."""

    return (
        series.astype("string")
        .str.replace(r"\.0$", "", regex=True)
        .str.strip()
    )


def _canonicalise(
    series: pd.Series,
    allowed_values: list[str],
    fallback: str,
) -> tuple[pd.Series, int]:
    cleaned = _clean_text(series)
    lookup = {value.lower(): value for value in allowed_values}
    mapped = cleaned.map(
        lambda value: lookup.get(str(value).lower(), fallback)
        if pd.notna(value)
        else fallback
    )
    replaced = int(
        (
            cleaned.notna()
            & ~cleaned.map(lambda value: str(value).lower() in lookup)
        ).sum()
    )
    return mapped.astype("string"), replaced


def clean_data(
    df: pd.DataFrame,
    save_report: bool = True,
    report_path: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean the curated transaction dataframe and return (clean_df, report)."""

    original_rows = len(df)
    original_fraud = int(
        (pd.to_numeric(df.get(TARGET_COLUMN), errors="coerce") == 1).sum()
    )
    missing_before = {
        column: int(count)
        for column, count in df.isna().sum().items()
        if int(count) > 0
    }

    work = df.copy()
    work.columns = [str(column).strip() for column in work.columns]
    if "Unnamed: 0" in work.columns:
        work = work.drop(columns=["Unnamed: 0"])

    # ---------------------------------------------------------------
    # Identifiers and timestamps
    # ---------------------------------------------------------------
    work[CUSTOMER_ID_COLUMN] = _as_identifier(work[CUSTOMER_ID_COLUMN])
    work[TRANSACTION_ID_COLUMN] = _as_identifier(work[TRANSACTION_ID_COLUMN])
    work[TIMESTAMP_COLUMN] = pd.to_datetime(
        work[TIMESTAMP_COLUMN], errors="coerce"
    )

    exact_duplicates = int(work.duplicated().sum())
    work = work.drop_duplicates(keep="first")
    duplicate_ids = int(work[TRANSACTION_ID_COLUMN].duplicated().sum())
    work = work.drop_duplicates(subset=[TRANSACTION_ID_COLUMN], keep="first")

    invalid_timestamps = int(work[TIMESTAMP_COLUMN].isna().sum())
    work = work.dropna(subset=[TIMESTAMP_COLUMN])

    # ---------------------------------------------------------------
    # Numeric values and target
    # ---------------------------------------------------------------
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce")
    invalid_amounts = int(
        (
            work["amount"].isna()
            | (work["amount"] <= 0)
            | (work["amount"] > 1_000_000)
        ).sum()
    )
    work = work[
        work["amount"].notna()
        & (work["amount"] > 0)
        & (work["amount"] <= 1_000_000)
    ].copy()

    work[TARGET_COLUMN] = pd.to_numeric(work[TARGET_COLUMN], errors="coerce")
    invalid_targets = int(work[TARGET_COLUMN].isna().sum())
    work = work[work[TARGET_COLUMN].isin([0, 1])].copy()
    work[TARGET_COLUMN] = work[TARGET_COLUMN].astype(int)

    work["customer_age"] = pd.to_numeric(work["customer_age"], errors="coerce")
    invalid_customer_age = int(
        (work["customer_age"].isna() | ~work["customer_age"].between(18, 100)).sum()
    )
    work.loc[~work["customer_age"].between(18, 100), "customer_age"] = np.nan
    age_median = float(work["customer_age"].median())
    work["customer_age"] = work["customer_age"].fillna(age_median)

    work["city_population"] = pd.to_numeric(
        work["city_population"], errors="coerce"
    )
    invalid_population = int(
        (work["city_population"].isna() | (work["city_population"] < 0)).sum()
    )
    work.loc[work["city_population"] < 0, "city_population"] = np.nan
    population_median = float(work["city_population"].median())
    work["city_population"] = work["city_population"].fillna(population_median)

    for column in ["customer_lat", "customer_long", "merchant_lat", "merchant_long"]:
        work[column] = pd.to_numeric(work[column], errors="coerce")
    work.loc[~work["customer_lat"].between(-90, 90), "customer_lat"] = np.nan
    work.loc[~work["customer_long"].between(-180, 180), "customer_long"] = np.nan
    work.loc[~work["merchant_lat"].between(-90, 90), "merchant_lat"] = np.nan
    work.loc[~work["merchant_long"].between(-180, 180), "merchant_long"] = np.nan

    # ---------------------------------------------------------------
    # Text / categorical values
    # ---------------------------------------------------------------
    work["merchant"] = (
        _clean_text(work["merchant"])
        .str.replace(r"^\s*fraud_", "", regex=True)
        .fillna("Unknown Merchant")
    )
    work["city"] = _clean_text(work["city"]).fillna("Unknown City")
    work["state"] = (
        _clean_text(work["state"]).str.upper().fillna("Unknown")
    )
    work["gender"] = _clean_text(work["gender"]).str.upper().fillna("Unknown")
    work.loc[~work["gender"].isin(["F", "M"]), "gender"] = "Unknown"

    category_replacements: dict[str, int] = {}
    cleaned_category, replaced_category = _canonicalise(
        work["merchant_category"], MERCHANT_CATEGORY_VALUES, "Other"
    )
    work["merchant_category"] = cleaned_category
    category_replacements["merchant_category"] = replaced_category

    # Keep only states the model/UI understands; an unseen state is still a
    # valid location, but mapping it to "Unknown" keeps the encoder compact.
    cleaned_state, replaced_state = _canonicalise(
        work["state"], CATEGORY_VALUES["state"], "Unknown"
    )
    work["state"] = cleaned_state
    category_replacements["state"] = replaced_state

    work = work.dropna(subset=[CUSTOMER_ID_COLUMN])
    work[CUSTOMER_ID_COLUMN] = work[CUSTOMER_ID_COLUMN].astype(str)
    work[TRANSACTION_ID_COLUMN] = work[TRANSACTION_ID_COLUMN].astype(str)
    work = work.sort_values(
        [CUSTOMER_ID_COLUMN, TIMESTAMP_COLUMN, TRANSACTION_ID_COLUMN]
    ).reset_index(drop=True)

    if "data_origin" not in work.columns:
        work["data_origin"] = "unknown"

    final_fraud = int((work[TARGET_COLUMN] == 1).sum())
    report: dict[str, Any] = {
        "rows_before": int(original_rows),
        "rows_after": int(len(work)),
        "rows_removed": int(original_rows - len(work)),
        "fraud_before": original_fraud,
        "fraud_after": final_fraud,
        "fraud_rate_after": float(work[TARGET_COLUMN].mean()),
        "missing_values_before": missing_before,
        "exact_duplicates_removed": exact_duplicates,
        "duplicate_transaction_ids_removed": duplicate_ids,
        "invalid_timestamps_removed": invalid_timestamps,
        "invalid_or_impossible_amounts_removed": invalid_amounts,
        "invalid_targets_removed": invalid_targets,
        "invalid_customer_ages_imputed": invalid_customer_age,
        "invalid_city_populations_imputed": invalid_population,
        "customer_age_median_used": round(age_median, 2),
        "city_population_median_used": round(population_median, 2),
        "categorical_values_normalised_or_replaced": category_replacements,
        "decisions": [
            "Exact duplicate rows were removed (keep first).",
            "Duplicate transaction IDs were removed (keep first).",
            "Rows with unparseable timestamps were removed because chronological order is required.",
            "Rows with missing, non-positive or above-$1,000,000 amounts were removed as invalid.",
            "Rows with a target other than 0/1 were removed.",
            "Customer ages outside 18-100 were treated as missing and imputed with the median.",
            "Negative city populations were treated as missing and imputed with the median.",
            "Invalid coordinates were set to missing; distance features then fall back to the pipeline imputer.",
            "Merchant names had the source's universal 'fraud_' prefix removed.",
            "Unknown merchant categories, states and genders use explicit fallback labels.",
        ],
        "class_distribution_after": {
            "legitimate": int((work[TARGET_COLUMN] == 0).sum()),
            "fraud": final_fraud,
        },
    }

    if save_report:
        report_path = report_path or (REPORTS_DIR / "data_cleaning_report.json")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)

    return work, report
