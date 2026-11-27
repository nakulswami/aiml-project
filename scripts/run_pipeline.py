"""Run the complete FraudShield AI offline pipeline.

Usage
-----
    python -m scripts.run_pipeline

Stages
------
1. Load and validate the public Sparkov sample
2. Clean the data and save an auditable report
3. Engineer prior-only behavioural features
4. Generate EDA figures
5. Create a stratified train/test split (test held out)
6. Train three classifiers and select the best by training-set CV
7. Evaluate every classifier on the untouched test set
8. Fit Isolation Forest and exploratory customer segments
9. Build customer behavioural profiles from the training split
10. Compute global feature importance and save explanation background

The test set is never used for model selection.  All generated artifacts are
written to ``outputs/`` and ``models/``.
"""

from __future__ import annotations

import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.anomaly_detection import run_anomaly_detection, run_customer_segmentation
from scripts.behavioural_analysis import (
    build_customer_profiles,
    save_profiles,
    summarize_behaviour,
)
from scripts.config import (
    CLEANED_DATA_PATH,
    EDA_DIR,
    EVALUATION_DIR,
    FEATURES_DATA_PATH,
    REPORTS_DIR,
    STATIC_IMAGES_DIR,
    VISUALIZATIONS_DIR,
    ensure_directories,
)
from scripts.data_cleaning import clean_data
from scripts.data_loader import (
    describe_dataset,
    load_raw_data,
    load_source_metadata,
    validate_raw_data,
)
from scripts.data_splitting import split_data
from scripts.data_visualization import run_eda
from scripts.evaluate_models import evaluate_models
from scripts.explainability import compute_global_importance, save_background_values
from scripts.feature_engineering import engineer_features, feature_summary
from scripts.train_models import load_model, train_and_select


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)


def publish_figures() -> list[str]:
    """Copy generated figures into static/images so Flask can serve them."""

    STATIC_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for source_dir in [EDA_DIR, EVALUATION_DIR, VISUALIZATIONS_DIR]:
        for figure in sorted(source_dir.glob("*.png")):
            destination = STATIC_IMAGES_DIR / figure.name
            shutil.copy2(figure, destination)
            copied.append(figure.name)
    return copied


def run_pipeline() -> dict[str, Any]:
    started = time.perf_counter()
    ensure_directories()
    timings: dict[str, float] = {}

    def stage(name: str, start: float) -> None:
        timings[name] = round(time.perf_counter() - start, 2)
        print(f"  [{timings[name]:>7.2f}s] {name}")

    print("=" * 72)
    print("FraudShield AI - offline pipeline")
    print("=" * 72)

    # 1. Load and validate -------------------------------------------------
    start = time.perf_counter()
    print("\n[1/10] Loading and validating the public sample...")
    raw_df = load_raw_data()
    validation = validate_raw_data(raw_df)
    _write_json(REPORTS_DIR / "data_validation.json", validation)
    print(
        f"  {validation['rows']:,} rows, {validation['customer_count']:,} customers, "
        f"{validation['fraud_count']:,} frauds ({validation['fraud_rate']:.3%})"
    )
    stage("load_validate", start)

    # 2. Clean -------------------------------------------------------------
    start = time.perf_counter()
    print("\n[2/10] Cleaning data...")
    clean_df, cleaning_report = clean_data(raw_df)
    CLEANED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(CLEANED_DATA_PATH, index=False)
    print(
        f"  {cleaning_report['rows_after']:,} rows retained "
        f"({cleaning_report['rows_removed']:,} removed)"
    )
    stage("clean", start)

    # 3. Features ----------------------------------------------------------
    start = time.perf_counter()
    print("\n[3/10] Engineering prior-only behavioural features...")
    feature_df = engineer_features(clean_df)
    feature_df.to_csv(FEATURES_DATA_PATH, index=False)
    summary = feature_summary(feature_df)
    _write_json(REPORTS_DIR / "feature_summary.json", summary)
    print(
        f"  {summary['total_features']} features; "
        f"{summary['rows_with_prior_history']:,} rows have prior history"
    )
    stage("feature_engineering", start)

    # 4. EDA ---------------------------------------------------------------
    start = time.perf_counter()
    print("\n[4/10] Generating EDA figures...")
    eda = run_eda(feature_df, raw_df=raw_df)
    print(f"  {len(eda['figures'])} figures written to outputs/eda")
    stage("eda", start)

    # 5. Split -------------------------------------------------------------
    start = time.perf_counter()
    print("\n[5/10] Creating the stratified train/test split...")
    train_df, test_df, split_metadata = split_data(feature_df)
    print(
        f"  train {len(train_df):,} rows / test {len(test_df):,} rows; "
        f"test frauds {split_metadata['test_fraud']:,}"
    )
    stage("split", start)

    # 6. Train -------------------------------------------------------------
    start = time.perf_counter()
    print("\n[6/10] Training classifiers with training-set cross-validation...")
    selection = train_and_select(train_df)
    print(f"  selected: {selection['best_model_name']}")
    stage("train", start)

    # 7. Evaluate ----------------------------------------------------------
    start = time.perf_counter()
    print("\n[7/10] Evaluating all classifiers on the held-out test set...")
    metrics = evaluate_models(test_df, train_df=train_df)
    best_metrics = metrics["models"][metrics["best_model_key"]]
    print(
        f"  best model F1={best_metrics['f1']:.3f}, "
        f"recall={best_metrics['recall']:.3f}, "
        f"precision={best_metrics['precision']:.3f}"
    )
    stage("evaluate", start)

    # 8. Anomaly detection and segmentation --------------------------------
    start = time.perf_counter()
    print("\n[8/10] Fitting Isolation Forest and exploratory segments...")
    anomaly = run_anomaly_detection(train_df, test_df)
    segmentation = run_customer_segmentation(train_df)
    print(
        f"  anomaly rate {anomaly['anomaly_rate_test']:.2%}; "
        f"{segmentation['customers']} customers segmented"
    )
    stage("anomaly_segmentation", start)

    # 9. Behavioural profiles ---------------------------------------------
    start = time.perf_counter()
    print("\n[9/10] Building customer behavioural profiles from the training split...")
    profiles = build_customer_profiles(train_df)
    save_profiles(profiles)
    behaviour_summary = summarize_behaviour(test_df, profiles)
    print(
        f"  {len(profiles)} profiles; mean behavioural score "
        f"{behaviour_summary['mean_behaviour_score']:.1f}"
    )
    stage("behaviour", start)

    # 10. Explainability ---------------------------------------------------
    start = time.perf_counter()
    print("\n[10/10] Computing global feature importance and explanation baseline...")
    background = save_background_values(train_df)
    best_pipeline = load_model()
    importance = compute_global_importance(best_pipeline, test_df)
    print(
        "  top features: "
        + ", ".join(row["feature"] for row in importance["features"][:5])
    )
    stage("explainability", start)

    published = publish_figures()
    print(f"  Published {len(published)} figures to static/images")

    # Summary --------------------------------------------------------------
    dataset_summary = describe_dataset(raw_df)
    pipeline_summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_summary,
        "source_metadata": load_source_metadata(),
        "split": split_metadata,
        "feature_summary": summary,
        "selected_model": selection["best_model_name"],
        "selection_basis": selection["selection_basis"],
        "test_metrics": {
            "accuracy": best_metrics["accuracy"],
            "precision": best_metrics["precision"],
            "recall": best_metrics["recall"],
            "f1": best_metrics["f1"],
            "roc_auc": best_metrics["roc_auc"],
            "pr_auc": best_metrics["pr_auc"],
        },
        "anomaly": {
            "anomaly_rate_test": anomaly["anomaly_rate_test"],
            "fraud_anomaly_rate": anomaly["fraud_anomaly_rate"],
            "legitimate_anomaly_rate": anomaly["legitimate_anomaly_rate"],
        },
        "behaviour": {
            "profiles": len(profiles),
            "mean_behaviour_score": behaviour_summary["mean_behaviour_score"],
            "mean_behaviour_score_fraud": behaviour_summary[
                "mean_behaviour_score_fraud"
            ],
        },
        "explanation_background_features": len(background),
        "timings_seconds": timings,
        "total_seconds": round(time.perf_counter() - started, 2),
        "disclaimer": (
            "Public synthetic Sparkov sample; academic prototype, not a "
            "production fraud system."
        ),
    }
    _write_json(REPORTS_DIR / "pipeline_summary.json", pipeline_summary)

    print("\n" + "=" * 72)
    print("Pipeline complete")
    print(f"  Total time: {pipeline_summary['total_seconds']:.1f}s")
    print(f"  Best model: {pipeline_summary['selected_model']}")
    print(
        "  Test F1: {f1:.3f} | Recall: {recall:.3f} | Precision: {precision:.3f}".format(
            **pipeline_summary["test_metrics"]
        )
    )
    print("  Summary: outputs/reports/pipeline_summary.json")
    print("=" * 72)
    return pipeline_summary


if __name__ == "__main__":
    run_pipeline()
