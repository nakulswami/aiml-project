"""Train and compare the supervised fraud classifiers.

Model selection uses **cross-validation on the training set only**.  The
held-out test set is evaluated later by ``evaluate_models.py`` and is never
used to choose the deployed model.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from scripts.config import (
    CATEGORICAL_FEATURES,
    CV_FOLDS,
    FEATURE_COLUMNS,
    MODEL_DECISION_THRESHOLD,
    MODEL_NAMES,
    MODELS_DIR,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COLUMN,
)

SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def build_preprocessor() -> ColumnTransformer:
    """Build a preprocessing transformer that is fitted inside each CV fold."""

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_models() -> dict[str, Pipeline]:
    """Return the three required classifiers with class-imbalance handling.

    ``class_weight='balanced'`` is used instead of SMOTE so that the
    resampling decision is transparent and no synthetic fraud examples are
    created before the train/test split.
    """

    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=3000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        solver="liblinear",
                    ),
                ),
            ]
        ),
        "decision_tree": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        max_depth=8,
                        min_samples_leaf=20,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=220,
                        max_depth=16,
                        min_samples_leaf=4,
                        class_weight="balanced_subsample",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def _cv_summary(cv_result: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for metric in SCORING:
        test_key = f"test_{metric}"
        train_key = f"train_{metric}"
        summary[metric] = {
            "cv_mean": float(np.mean(cv_result[test_key])),
            "cv_std": float(np.std(cv_result[test_key])),
            "train_mean": float(np.mean(cv_result[train_key])),
        }
    summary["fit_time_mean_seconds"] = float(np.mean(cv_result["fit_time"]))
    return summary


def train_and_select(
    train_df: pd.DataFrame,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    run_cv: bool = True,
) -> dict[str, Any]:
    """Fit all models, run CV, and persist the CV-selected best model."""

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN].astype(int)
    models = build_models()

    cv = StratifiedKFold(
        n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )
    cv_results: dict[str, Any] = {}

    for key, pipeline in models.items():
        print(f"  Cross-validating {MODEL_NAMES[key]}...")
        if run_cv:
            result = cross_validate(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                scoring=SCORING,
                return_train_score=True,
                n_jobs=-1,
                error_score="raise",
            )
            cv_results[key] = _cv_summary(result)
        else:
            cv_results[key] = {}

    # Selection is based on training-set CV only.  F1 is the primary metric,
    # recall is the first tie-breaker and ROC-AUC is the second.
    def selection_key(key: str) -> tuple[float, float, float]:
        result = cv_results.get(key, {})
        return (
            result.get("f1", {}).get("cv_mean", -1.0),
            result.get("recall", {}).get("cv_mean", -1.0),
            result.get("roc_auc", {}).get("cv_mean", -1.0),
        )

    best_key = max(models, key=selection_key)
    print(f"  CV-selected model: {MODEL_NAMES[best_key]}")

    # Fit every model on the full training set so the evaluation stage can
    # compare them on the untouched test set.
    for key, pipeline in models.items():
        print(f"  Fitting {MODEL_NAMES[key]} on the full training set...")
        pipeline.fit(X_train, y_train)
        joblib.dump(pipeline, models_dir / f"{key}.joblib")

    best_pipeline = models[best_key]
    joblib.dump(best_pipeline, models_dir / "fraud_pipeline.joblib")

    # Save the fitted preprocessor separately.  The anomaly detector and the
    # explainability stage use it to transform features consistently.
    preprocessor = best_pipeline.named_steps["preprocessor"]
    joblib.dump(preprocessor, models_dir / "preprocessor.joblib")

    feature_names = list(preprocessor.get_feature_names_out())
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "best_model_key": best_key,
        "best_model_name": MODEL_NAMES[best_key],
        "selection_basis": (
            "5-fold stratified cross-validation on the training set; "
            "F1 (fraud class) primary, recall first tie-breaker, ROC-AUC second."
        ),
        "decision_threshold": MODEL_DECISION_THRESHOLD,
        "random_state": RANDOM_STATE,
        "cv_folds": CV_FOLDS,
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "transformed_feature_names": feature_names,
        "train_rows": int(len(train_df)),
        "train_fraud": int(y_train.sum()),
        "model_names": MODEL_NAMES,
    }
    with (models_dir / "model_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    selection = {
        **metadata,
        "cv_results": cv_results,
        "selected_model_cv": cv_results.get(best_key, {}),
        "note": (
            "The held-out test set was not used for model selection. "
            "It is evaluated only after this step."
        ),
    }
    with (models_dir / "model_selection.json").open("w", encoding="utf-8") as handle:
        json.dump(selection, handle, indent=2)
    with (reports_dir / "cv_results.json").open("w", encoding="utf-8") as handle:
        json.dump(cv_results, handle, indent=2)

    return selection


def load_model(path: Path | None = None) -> Pipeline:
    """Load the saved best pipeline (or another saved model)."""

    path = path or (MODELS_DIR / "fraud_pipeline.joblib")
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found: {path}. Run the ML pipeline first: "
            "`python scripts/run_pipeline.py`."
        )
    return joblib.load(path)
