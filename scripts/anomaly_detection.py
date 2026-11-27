"""Unsupervised anomaly detection and exploratory customer segmentation.

Isolation Forest identifies transactions that differ from the general
transaction population.  An anomaly is **not** a fraud prediction: it is an
additional signal that can raise review priority.  K-Means is used only for
exploratory customer segmentation and never as evidence of fraud.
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
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler

from scripts.config import (
    ANOMALY_CONTAMINATION,
    FEATURE_COLUMNS,
    MODELS_DIR,
    N_CLUSTERS,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COLUMN,
    VISUALIZATIONS_DIR,
)
from scripts.train_models import build_preprocessor

sns.set_theme(style="whitegrid", palette="deep")


def normalize_anomaly_score(raw_score: float, calibration_scores: np.ndarray) -> float:
    """Map a raw Isolation Forest score to an empirical percentile (0-100).

    ``raw_score`` is ``-score_samples`` so larger values mean more anomalous.
    The percentile is calculated against the training distribution, which makes
    the score comparable across requests.  It is a relative anomaly score, not
    a probability of fraud.
    """

    if calibration_scores is None or len(calibration_scores) == 0:
        return 50.0
    sorted_scores = np.sort(np.asarray(calibration_scores, dtype=float))
    position = np.searchsorted(sorted_scores, float(raw_score), side="right")
    return float(np.clip(position / len(sorted_scores) * 100.0, 0.0, 100.0))


def _save_anomaly_plot(
    train_scores: np.ndarray,
    test_scores: np.ndarray,
    y_test: np.ndarray,
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    sns.histplot(
        train_scores,
        bins=40,
        ax=axes[0],
        color="#4f7cac",
        label="Training transactions",
    )
    axes[0].set_title("Isolation Forest anomaly score distribution")
    axes[0].set_xlabel("Anomaly score (-score_samples; higher = more unusual)")
    axes[0].set_ylabel("Transactions")
    axes[0].legend(fontsize=8)

    score_df = pd.DataFrame(
        {
            "anomaly_score": test_scores,
            "Class": np.where(y_test == 1, "Fraud", "Legitimate"),
        }
    )
    sns.boxplot(
        data=score_df,
        x="Class",
        y="anomaly_score",
        hue="Class",
        legend=False,
        ax=axes[1],
        palette={"Legitimate": "#2f9e8f", "Fraud": "#e05263"},
        showfliers=False,
    )
    axes[1].set_title("Anomaly score by true class (test set)")
    axes[1].set_ylabel("Anomaly score")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_anomaly_detection(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    visualizations_dir: Path = VISUALIZATIONS_DIR,
) -> dict[str, Any]:
    """Fit Isolation Forest and save its artifacts and descriptive evaluation."""

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    visualizations_dir.mkdir(parents=True, exist_ok=True)

    preprocessor_path = models_dir / "preprocessor.joblib"
    if preprocessor_path.exists():
        preprocessor = joblib.load(preprocessor_path)
    else:
        preprocessor = build_preprocessor()
        preprocessor.fit(train_df[FEATURE_COLUMNS])

    X_train = preprocessor.transform(train_df[FEATURE_COLUMNS])
    X_test = preprocessor.transform(test_df[FEATURE_COLUMNS])

    model = IsolationForest(
        n_estimators=220,
        contamination=ANOMALY_CONTAMINATION,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train)

    train_raw = -model.score_samples(X_train)
    test_raw = -model.score_samples(X_test)
    calibration = np.sort(train_raw)
    test_scores = np.array(
        [normalize_anomaly_score(score, calibration) for score in test_raw]
    )
    test_flags = model.predict(X_test) == -1

    joblib.dump(model, models_dir / "isolation_forest.joblib")
    joblib.dump(calibration, models_dir / "anomaly_calibration.joblib")

    y_test = test_df[TARGET_COLUMN].astype(int).to_numpy()
    fraud_mask = y_test == 1
    legitimate_mask = y_test == 0
    anomaly_precision = float(
        precision_score(y_test, test_flags.astype(int), zero_division=0)
    )
    anomaly_recall = float(
        recall_score(y_test, test_flags.astype(int), zero_division=0)
    )
    anomaly_f1 = float(f1_score(y_test, test_flags.astype(int), zero_division=0))

    _save_anomaly_plot(
        train_raw,
        test_raw,
        y_test,
        visualizations_dir / "anomaly_scores.png",
    )

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": "IsolationForest",
        "contamination": ANOMALY_CONTAMINATION,
        "n_estimators": 220,
        "training_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "anomaly_rate_test": float(test_flags.mean()),
        "anomalies_flagged_test": int(test_flags.sum()),
        "fraud_anomaly_rate": float(test_flags[fraud_mask].mean())
        if fraud_mask.any()
        else None,
        "legitimate_anomaly_rate": float(test_flags[legitimate_mask].mean())
        if legitimate_mask.any()
        else None,
        "overlap_with_fraud_label": {
            "precision": anomaly_precision,
            "recall": anomaly_recall,
            "f1": anomaly_f1,
        },
        "mean_anomaly_score": {
            "fraud": float(test_scores[fraud_mask].mean()) if fraud_mask.any() else None,
            "legitimate": float(test_scores[legitimate_mask].mean())
            if legitimate_mask.any()
            else None,
        },
        "score_quantiles_test": {
            "p50": float(np.percentile(test_scores, 50)),
            "p90": float(np.percentile(test_scores, 90)),
            "p95": float(np.percentile(test_scores, 95)),
            "p99": float(np.percentile(test_scores, 99)),
        },
        "interpretation": (
            "Isolation Forest flags unusual transactions, not proven fraud. "
            "The overlap metrics are descriptive only; the anomaly detector is "
            "not trained on fraud labels and must not be presented as a classifier."
        ),
    }

    with (reports_dir / "anomaly_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)

    anomaly_scores = test_df[
        ["transaction_id", "customer_id", "timestamp", "amount", TARGET_COLUMN]
    ].copy()
    anomaly_scores["anomaly_score"] = test_scores
    anomaly_scores["anomaly_flag"] = test_flags.astype(int)
    anomaly_scores.to_csv(reports_dir / "test_anomaly_scores.csv", index=False)

    return result


def run_customer_segmentation(
    train_df: pd.DataFrame,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    visualizations_dir: Path = VISUALIZATIONS_DIR,
) -> dict[str, Any]:
    """Run exploratory K-Means segmentation on customer-level behaviour."""

    customer_features = (
        train_df.groupby("customer_id")
        .agg(
            transaction_count=("transaction_id", "count"),
            avg_amount=("amount", "mean"),
            std_amount=("amount", "std"),
            avg_hour=("txn_hour", "mean"),
            unique_merchants=("merchant", "nunique"),
            unique_cities=("city", "nunique"),
            night_share=("is_night", "mean"),
            weekend_share=("is_weekend", "mean"),
            avg_velocity=("txn_velocity_24h", "mean"),
            avg_distance_km=("distance_from_home_km", "mean"),
        )
        .reset_index()
    )
    customer_features["std_amount"] = customer_features["std_amount"].fillna(0.0)
    customer_features["avg_distance_km"] = customer_features[
        "avg_distance_km"
    ].fillna(0.0)

    feature_columns = [
        "transaction_count",
        "avg_amount",
        "std_amount",
        "avg_hour",
        "unique_merchants",
        "unique_cities",
        "night_share",
        "weekend_share",
        "avg_velocity",
        "avg_distance_km",
    ]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(customer_features[feature_columns])

    kmeans = KMeans(
        n_clusters=N_CLUSTERS,
        random_state=RANDOM_STATE,
        n_init=10,
    )
    cluster_labels = kmeans.fit_predict(scaled)
    customer_features["segment"] = cluster_labels

    joblib.dump(
        {"scaler": scaler, "kmeans": kmeans, "feature_columns": feature_columns},
        models_dir / "kmeans_segmentation.joblib",
    )

    cluster_summary = (
        customer_features.groupby("segment")
        .agg(
            customers=("customer_id", "count"),
            avg_transaction_count=("transaction_count", "mean"),
            avg_amount=("avg_amount", "mean"),
            avg_hour=("avg_hour", "mean"),
            avg_unique_merchants=("unique_merchants", "mean"),
            avg_unique_cities=("unique_cities", "mean"),
            night_share=("night_share", "mean"),
            weekend_share=("weekend_share", "mean"),
            avg_velocity=("avg_velocity", "mean"),
            avg_distance_km=("avg_distance_km", "mean"),
        )
        .round(3)
        .reset_index()
    )
    customer_features.to_csv(reports_dir / "customer_segments.csv", index=False)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    components = pca.fit_transform(scaled)
    plot_df = pd.DataFrame(
        {
            "pc1": components[:, 0],
            "pc2": components[:, 1],
            "segment": customer_features["segment"].astype(str),
        }
    )
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    sns.scatterplot(
        data=plot_df,
        x="pc1",
        y="pc2",
        hue="segment",
        palette="deep",
        alpha=0.75,
        ax=ax,
    )
    ax.set_title("Exploratory customer segments (K-Means, PCA projection)")
    ax.set_xlabel("Principal component 1")
    ax.set_ylabel("Principal component 2")
    fig.tight_layout()
    fig.savefig(
        visualizations_dir / "customer_segments.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "K-Means",
        "n_clusters": N_CLUSTERS,
        "customers": int(len(customer_features)),
        "features_used": feature_columns,
        "cluster_summary": cluster_summary.to_dict(orient="records"),
        "explained_variance_pca": [float(value) for value in pca.explained_variance_ratio_],
        "interpretation": (
            "Segments describe transaction behaviour only. They are exploratory "
            "and do not prove that a customer or segment is fraudulent."
        ),
    }
    with (reports_dir / "segmentation_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(result, handle, indent=2)

    return result
