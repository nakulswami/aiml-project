"""Evaluate saved classifiers on the untouched held-out test set."""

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
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)

from scripts.config import (
    EVALUATION_DIR,
    FEATURE_COLUMNS,
    MODEL_DECISION_THRESHOLD,
    MODEL_NAMES,
    MODELS_DIR,
    REPORTS_DIR,
    TARGET_COLUMN,
    TEST_SPLIT_PATH,
)

sns.set_theme(style="whitegrid", palette="deep")
COLORS = {
    "logistic_regression": "#4f7cac",
    "decision_tree": "#e0a458",
    "random_forest": "#2f9e8f",
}


def _safe_auc(y_true: np.ndarray, y_prob: np.ndarray, metric: str) -> float | None:
    try:
        if metric == "roc_auc":
            return float(roc_auc_score(y_true, y_prob))
        return float(average_precision_score(y_true, y_prob))
    except ValueError:
        return None


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, Any]:
    """Calculate the metrics required by the project brief."""

    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": _safe_auc(y_true, y_prob, "roc_auc"),
        "pr_auc": _safe_auc(y_true, y_prob, "pr_auc"),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "support": {
            "legitimate": int((y_true == 0).sum()),
            "fraud": int((y_true == 1).sum()),
        },
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["Legitimate", "Fraud"],
            output_dict=True,
            zero_division=0,
        ),
    }


def _plot_confusion_matrix(
    matrix: np.ndarray,
    model_name: str,
    path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Legitimate", "Fraud"],
        yticklabels=["Legitimate", "Fraud"],
        ax=ax,
    )
    ax.set_title(f"Confusion matrix - {model_name}")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_curves(
    curves: dict[str, dict[str, Any]],
    output_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for key, values in curves.items():
        axes[0].plot(
            values["fpr"],
            values["tpr"],
            label=f"{MODEL_NAMES[key]} (AUC={values['roc_auc']:.3f})",
            color=COLORS.get(key),
            linewidth=2,
        )
        axes[1].plot(
            values["recall"],
            values["precision"],
            label=f"{MODEL_NAMES[key]} (AP={values['pr_auc']:.3f})",
            color=COLORS.get(key),
            linewidth=2,
        )
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#9aa7b2", linewidth=1)
    axes[0].set_title("ROC curves - held-out test set")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].legend(loc="lower right", fontsize=8)

    axes[1].set_title("Precision-recall curves - held-out test set")
    axes[1].set_xlabel("Recall (fraud class)")
    axes[1].set_ylabel("Precision (fraud class)")
    axes[1].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "roc_precision_recall_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_comparison(metrics: dict[str, Any], path: Path) -> None:
    metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]
    x = np.arange(len(metric_names))
    width = 0.26
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for offset, (key, model_metrics) in zip([-width, 0, width], metrics.items()):
        values = [model_metrics.get(metric) or 0 for metric in metric_names]
        ax.bar(
            x + offset,
            values,
            width,
            label=MODEL_NAMES[key],
            color=COLORS.get(key),
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison on the held-out test set")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_models(
    test_df: pd.DataFrame,
    train_df: pd.DataFrame | None = None,
    models_dir: Path = MODELS_DIR,
    output_dir: Path = EVALUATION_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    """Load every saved model, evaluate it, and write reports/figures."""

    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    selection_path = models_dir / "model_selection.json"
    if not selection_path.exists():
        raise FileNotFoundError(
            "model_selection.json is missing. Run the training stage first."
        )
    with selection_path.open("r", encoding="utf-8") as handle:
        selection = json.load(handle)

    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN].astype(int).to_numpy()
    X_train = train_df[FEATURE_COLUMNS] if train_df is not None else None
    y_train = (
        train_df[TARGET_COLUMN].astype(int).to_numpy()
        if train_df is not None
        else None
    )

    all_metrics: dict[str, Any] = {}
    curves: dict[str, dict[str, Any]] = {}

    for key, display_name in MODEL_NAMES.items():
        model_path = models_dir / f"{key}.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Saved model not found: {model_path}")
        model = joblib.load(model_path)

        probabilities = model.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= MODEL_DECISION_THRESHOLD).astype(int)
        metrics = calculate_metrics(y_test, predictions, probabilities)
        metrics["display_name"] = display_name
        metrics["decision_threshold"] = MODEL_DECISION_THRESHOLD
        metrics["cv"] = selection.get("cv_results", {}).get(key, {})

        if X_train is not None and y_train is not None:
            train_probabilities = model.predict_proba(X_train)[:, 1]
            train_predictions = (
                train_probabilities >= MODEL_DECISION_THRESHOLD
            ).astype(int)
            train_metrics = calculate_metrics(
                y_train, train_predictions, train_probabilities
            )
            metrics["train_metrics"] = {
                metric: train_metrics[metric]
                for metric in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
            }
            metrics["overfitting_gap"] = {
                "accuracy": train_metrics["accuracy"] - metrics["accuracy"],
                "f1": train_metrics["f1"] - metrics["f1"],
            }

        all_metrics[key] = metrics

        matrix = np.array(
            [
                [
                    metrics["confusion_matrix"]["true_negative"],
                    metrics["confusion_matrix"]["false_positive"],
                ],
                [
                    metrics["confusion_matrix"]["false_negative"],
                    metrics["confusion_matrix"]["true_positive"],
                ],
            ]
        )
        _plot_confusion_matrix(
            matrix, display_name, output_dir / f"confusion_matrix_{key}.png"
        )

        fpr, tpr, _ = roc_curve(y_test, probabilities)
        precision, recall, _ = precision_recall_curve(y_test, probabilities)
        curves[key] = {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "roc_auc": metrics["roc_auc"] or 0.0,
            "pr_auc": metrics["pr_auc"] or 0.0,
        }

    _plot_curves(curves, output_dir)
    _plot_comparison(all_metrics, output_dir / "model_comparison.png")

    # Save a per-transaction prediction file for the best model.  This is useful
    # for auditing but is not used for model selection.
    best_key = selection["best_model_key"]
    best_model = joblib.load(models_dir / f"{best_key}.joblib")
    best_probabilities = best_model.predict_proba(X_test)[:, 1]
    predictions_df = test_df[
        ["transaction_id", "customer_id", "timestamp", "amount", TARGET_COLUMN]
    ].copy()
    predictions_df["fraud_probability"] = best_probabilities
    predictions_df["predicted_class"] = (
        best_probabilities >= MODEL_DECISION_THRESHOLD
    ).astype(int)
    predictions_df.to_csv(reports_dir / "test_predictions.csv", index=False)

    comparison_rows = []
    for key, metrics in all_metrics.items():
        comparison_rows.append(
            {
                "model": key,
                "display_name": metrics["display_name"],
                "accuracy": round(metrics["accuracy"], 4),
                "precision": round(metrics["precision"], 4),
                "recall": round(metrics["recall"], 4),
                "f1": round(metrics["f1"], 4),
                "roc_auc": round(metrics["roc_auc"] or 0, 4),
                "pr_auc": round(metrics["pr_auc"] or 0, 4),
                "cv_f1_mean": round(
                    metrics.get("cv", {}).get("f1", {}).get("cv_mean", 0), 4
                ),
                "cv_recall_mean": round(
                    metrics.get("cv", {}).get("recall", {}).get("cv_mean", 0), 4
                ),
                "true_positive": metrics["confusion_matrix"]["true_positive"],
                "false_positive": metrics["confusion_matrix"]["false_positive"],
                "false_negative": metrics["confusion_matrix"]["false_negative"],
                "true_negative": metrics["confusion_matrix"]["true_negative"],
            }
        )
    comparison_df = pd.DataFrame(comparison_rows).sort_values("f1", ascending=False)
    comparison_df.to_csv(reports_dir / "model_comparison.csv", index=False)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "best_model_key": best_key,
        "best_model_name": MODEL_NAMES[best_key],
        "selection_basis": selection.get("selection_basis"),
        "decision_threshold": MODEL_DECISION_THRESHOLD,
        "test_rows": int(len(test_df)),
        "test_fraud": int(y_test.sum()),
        "test_fraud_rate": float(y_test.mean()),
        "models": all_metrics,
        "figures": {
            "model_comparison": "outputs/evaluation/model_comparison.png",
            "roc_precision_recall_curves": "outputs/evaluation/roc_precision_recall_curves.png",
            "confusion_matrices": {
                key: f"outputs/evaluation/confusion_matrix_{key}.png"
                for key in MODEL_NAMES
            },
        },
        "disclaimer": (
            "Metrics are measured on a synthetic demonstration dataset and are "
            "not evidence of production banking performance."
        ),
    }
    with (reports_dir / "model_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    classification_reports = {
        key: metrics["classification_report"]
        for key, metrics in all_metrics.items()
    }
    with (reports_dir / "classification_reports.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(classification_reports, handle, indent=2)

    return report


def load_test_data(path: Path = TEST_SPLIT_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Test split not found: {path}. Run the pipeline first."
        )
    return pd.read_csv(path, parse_dates=["timestamp"])
