"""Model explainability for global importance and single-transaction reasons.

Global importance uses permutation importance on the held-out test set: each
original feature is shuffled and the drop in average precision is measured.
This is model-agnostic and works for all three classifiers.

Single-transaction explanations use **occlusion sensitivity**: one feature at a
time is replaced with a typical training value and the resulting change in the
predicted fraud probability is reported.  These are local sensitivity
indicators, not Shapley values, and the UI labels them accordingly.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from scripts.config import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    MODELS_DIR,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COLUMN,
    VISUALIZATIONS_DIR,
)

sns.set_theme(style="whitegrid", palette="deep")


def build_background_values(train_df: pd.DataFrame) -> dict[str, Any]:
    """Typical value per feature, used as the neutral point for explanations."""

    background: dict[str, Any] = {}
    for column in NUMERIC_FEATURES:
        value = pd.to_numeric(train_df[column], errors="coerce").median()
        background[column] = None if pd.isna(value) else float(value)
    for column in CATEGORICAL_FEATURES:
        values = train_df[column].dropna()
        background[column] = str(values.mode().iloc[0]) if not values.empty else "Unknown"
    return background


def save_background_values(
    train_df: pd.DataFrame,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    background = build_background_values(train_df)
    models_dir.mkdir(parents=True, exist_ok=True)
    with (models_dir / "explanation_background.json").open("w", encoding="utf-8") as handle:
        json.dump(background, handle, indent=2)
    return background


def load_background_values(
    path: Path = MODELS_DIR / "explanation_background.json",
) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Explanation background not found: {path}. Run the pipeline first."
        )
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _human_feature_name(feature: str) -> str:
    return feature.replace("_", " ").replace("km", "(km)").strip().capitalize()


def explain_prediction(
    pipeline: Pipeline,
    feature_row: pd.DataFrame,
    background: dict[str, Any],
    top_n: int = 6,
) -> dict[str, Any]:
    """Estimate per-feature contributions for one transaction via occlusion."""

    if len(feature_row) != 1:
        raise ValueError("explain_prediction expects exactly one row.")

    baseline_probability = float(pipeline.predict_proba(feature_row)[0, 1])
    contributions: list[dict[str, Any]] = []

    for feature in FEATURE_COLUMNS:
        if feature not in feature_row.columns:
            continue
        replacement = background.get(feature)
        if replacement is None:
            continue
        perturbed = feature_row.copy()
        perturbed.loc[:, feature] = replacement
        perturbed_probability = float(pipeline.predict_proba(perturbed)[0, 1])
        delta = baseline_probability - perturbed_probability
        contributions.append(
            {
                "feature": feature,
                "label": _human_feature_name(feature),
                "value": _json_value(feature_row.iloc[0][feature]),
                "typical_value": _json_value(replacement),
                "probability_change": round(delta, 6),
                "direction": "increases risk" if delta >= 0 else "reduces risk",
            }
        )

    contributions.sort(key=lambda item: abs(item["probability_change"]), reverse=True)
    top = contributions[:top_n]
    return {
        "baseline_probability": round(baseline_probability, 6),
        "method": (
            "Occlusion sensitivity: each feature is replaced with a typical "
            "training value and the change in predicted fraud probability is "
            "measured. This is a local sensitivity check, not a causal claim."
        ),
        "top_contributions": top,
    }


def _json_value(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return round(float(value), 4)
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def compute_global_importance(
    pipeline: Pipeline,
    test_df: pd.DataFrame,
    sample_size: int = 1200,
    n_repeats: int = 3,
    reports_dir: Path = REPORTS_DIR,
    visualizations_dir: Path = VISUALIZATIONS_DIR,
) -> dict[str, Any]:
    """Permutation importance on the untouched test set."""

    reports_dir.mkdir(parents=True, exist_ok=True)
    visualizations_dir.mkdir(parents=True, exist_ok=True)

    sample = test_df
    if len(sample) > sample_size:
        sample = sample.sample(sample_size, random_state=RANDOM_STATE)
    X = sample[FEATURE_COLUMNS]
    y = sample[TARGET_COLUMN].astype(int)

    result = permutation_importance(
        pipeline,
        X,
        y,
        scoring="average_precision",
        n_repeats=n_repeats,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rows = [
        {
            "feature": feature,
            "label": _human_feature_name(feature),
            "importance_mean": float(result.importances_mean[index]),
            "importance_std": float(result.importances_std[index]),
        }
        for index, feature in enumerate(FEATURE_COLUMNS)
    ]
    rows.sort(key=lambda item: item["importance_mean"], reverse=True)

    plot_df = pd.DataFrame(rows).head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.barh(
        plot_df["label"],
        plot_df["importance_mean"],
        xerr=plot_df["importance_std"],
        color="#4f7cac",
        alpha=0.9,
    )
    ax.set_title("Permutation importance on the held-out test set")
    ax.set_xlabel("Drop in average precision when the feature is shuffled")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(
        visualizations_dir / "feature_importance.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": (
            "Permutation importance (average precision) on a reproducible "
            f"sample of {len(sample):,} held-out test transactions."
        ),
        "sample_size": int(len(sample)),
        "n_repeats": n_repeats,
        "features": rows,
        "top_features": [row["feature"] for row in rows[:10]],
        "note": (
            "Permutation importance describes this model on this dataset. "
            "It is not causal and can understate correlated features."
        ),
    }
    with (reports_dir / "feature_importance.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return payload


def load_feature_importance(
    path: Path = REPORTS_DIR / "feature_importance.json",
) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
