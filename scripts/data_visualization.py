"""Exploratory data analysis and saved visualisations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from scripts.config import EDA_DIR, TARGET_COLUMN, TIMESTAMP_COLUMN

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "font.size": 9,
    }
)


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_eda(
    df: pd.DataFrame,
    raw_df: pd.DataFrame | None = None,
    output_dir: Path = EDA_DIR,
) -> dict[str, Any]:
    """Create EDA figures and return a compact summary."""

    output_dir.mkdir(parents=True, exist_ok=True)
    work = df.copy()
    if "txn_hour" not in work.columns:
        work["txn_hour"] = pd.to_datetime(work[TIMESTAMP_COLUMN]).dt.hour

    # 1. Class distribution
    counts = work[TARGET_COLUMN].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(
        ["Legitimate", "Fraud"],
        [counts.get(0, 0), counts.get(1, 0)],
        color=["#2f9e8f", "#e05263"],
        width=0.55,
    )
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{int(height):,}",
            (bar.get_x() + bar.get_width() / 2, height),
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_title("Fraud vs legitimate transactions")
    ax.set_ylabel("Transactions")
    _save(fig, output_dir / "class_distribution.png")

    # 2. Amount distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    upper = float(work["amount"].quantile(0.99))
    plot_df = work[work["amount"] <= upper]
    sns.histplot(
        data=plot_df,
        x="amount",
        hue=plot_df[TARGET_COLUMN].map({0: "Legitimate", 1: "Fraud"}),
        bins=45,
        ax=axes[0],
        palette={"Legitimate": "#2f9e8f", "Fraud": "#e05263"},
        element="step",
        stat="density",
        common_norm=False,
    )
    axes[0].set_title("Amount distribution (99th percentile clipped)")
    axes[0].set_xlabel("Amount (USD)")
    sns.boxplot(
        data=work.assign(Class=work[TARGET_COLUMN].map({0: "Legitimate", 1: "Fraud"})),
        x="Class",
        y="amount",
        hue="Class",
        legend=False,
        ax=axes[1],
        palette={"Legitimate": "#2f9e8f", "Fraud": "#e05263"},
        showfliers=False,
    )
    axes[1].set_title("Amount by class (outliers hidden)")
    axes[1].set_ylabel("Amount (USD)")
    _save(fig, output_dir / "amount_distribution.png")

    # 3. Missing values before cleaning
    missing_source = raw_df if raw_df is not None else work
    missing = missing_source.isna().sum().sort_values(ascending=False)
    missing = missing[missing > 0]
    fig, ax = plt.subplots(figsize=(9, max(3, 0.3 * len(missing) + 1.5)))
    if len(missing):
        sns.barplot(x=missing.values, y=missing.index, ax=ax, color="#e0a458")
        ax.set_title("Missing values by column (before cleaning)")
        ax.set_xlabel("Missing count")
    else:
        ax.text(
            0.5,
            0.5,
            "No missing values detected in the public sample",
            ha="center",
            va="center",
        )
        ax.set_axis_off()
        ax.set_title("Missing values")
    _save(fig, output_dir / "missing_values.png")

    # 4. Correlation heatmap
    numeric_columns = [
        column
        for column in work.select_dtypes(include=[np.number]).columns
        if column not in {"txn_day", "txn_month"}
    ]
    correlation = work[numeric_columns].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(
        correlation,
        cmap="RdBu_r",
        center=0,
        annot=False,
        linewidths=0.3,
        cbar_kws={"shrink": 0.75},
        ax=ax,
    )
    ax.set_title("Correlation heatmap of numerical features")
    _save(fig, output_dir / "correlation_heatmap.png")

    # 5. Categorical distributions
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes = axes.flatten()
    for axis, column in zip(
        axes,
        ["merchant_category", "gender", "state", "city"],
    ):
        order = work[column].value_counts().head(15).index
        sns.countplot(data=work, y=column, order=order, ax=axis, color="#4f7cac")
        axis.set_title(f"{column.replace('_', ' ').title()} (top 15)")
        axis.set_xlabel("Transactions")
        axis.set_ylabel("")
    fig.suptitle("Categorical feature distributions", fontweight="bold")
    fig.tight_layout()
    _save(fig, output_dir / "categorical_distributions.png")

    # 6. Fraud by hour and category
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    hourly = (
        work.groupby("txn_hour")[TARGET_COLUMN]
        .agg(["count", "sum"])
        .reindex(range(24), fill_value=0)
    )
    hourly["fraud_rate"] = np.where(
        hourly["count"] > 0, hourly["sum"] / hourly["count"] * 100, 0
    )
    axes[0].bar(hourly.index, hourly["fraud_rate"], color="#e05263", alpha=0.85)
    axes[0].set_title("Fraud rate by transaction hour")
    axes[0].set_xlabel("Hour of day")
    axes[0].set_ylabel("Fraud rate (%)")

    category = (
        work.groupby("merchant_category")[TARGET_COLUMN]
        .agg(["count", "sum"])
        .sort_values("sum", ascending=False)
    )
    category["fraud_rate"] = category["sum"] / category["count"] * 100
    sns.barplot(
        x=category["fraud_rate"].values,
        y=category.index,
        ax=axes[1],
        color="#e05263",
    )
    axes[1].set_title("Fraud rate by merchant category")
    axes[1].set_xlabel("Fraud rate (%)")
    axes[1].set_ylabel("")
    fig.tight_layout()
    _save(fig, output_dir / "fraud_patterns.png")

    # 7. Customer transaction counts
    customer_counts = work.groupby("customer_id").size()
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(customer_counts, bins=30, ax=ax, color="#6a8eae")
    ax.set_title("Transactions per customer")
    ax.set_xlabel("Number of transactions")
    ax.set_ylabel("Customers")
    _save(fig, output_dir / "customer_transaction_counts.png")

    # 8. Monthly trend
    trend = (
        work.assign(
            month=pd.to_datetime(work[TIMESTAMP_COLUMN]).dt.to_period("M").astype(str)
        )
        .groupby("month")[TARGET_COLUMN]
        .agg(["count", "sum"])
        .reset_index()
    )
    trend["fraud_rate"] = trend["sum"] / trend["count"] * 100
    fig, ax1 = plt.subplots(figsize=(9, 4))
    ax1.bar(trend["month"], trend["count"], color="#b9c9d6", label="Transactions")
    ax1.set_ylabel("Transactions")
    ax1.tick_params(axis="x", rotation=35)
    ax2 = ax1.twinx()
    ax2.plot(
        trend["month"],
        trend["fraud_rate"],
        color="#e05263",
        marker="o",
        linewidth=2,
        label="Fraud rate",
    )
    ax2.set_ylabel("Fraud rate (%)")
    ax1.set_title("Monthly transaction volume and fraud rate")
    fig.tight_layout()
    _save(fig, output_dir / "monthly_trend.png")

    # 9. Distance from home by class
    if "distance_from_home_km" in work.columns:
        fig, ax = plt.subplots(figsize=(7, 4))
        distance_df = work.assign(
            Class=work[TARGET_COLUMN].map({0: "Legitimate", 1: "Fraud"})
        )
        sns.boxplot(
            data=distance_df,
            x="Class",
            y="distance_from_home_km",
            hue="Class",
            legend=False,
            ax=ax,
            palette={"Legitimate": "#2f9e8f", "Fraud": "#e05263"},
            showfliers=False,
        )
        ax.set_title("Distance from customer home to merchant by class")
        ax.set_ylabel("Distance (km)")
        _save(fig, output_dir / "distance_distribution.png")

    # Summary
    amount_by_class = (
        work.groupby(TARGET_COLUMN)["amount"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .rename(index={0: "legitimate", 1: "fraud"})
        .round(2)
    )
    summary: dict[str, Any] = {
        "rows": int(len(work)),
        "customers": int(work["customer_id"].nunique()),
        "date_range": [
            str(pd.to_datetime(work[TIMESTAMP_COLUMN]).min()),
            str(pd.to_datetime(work[TIMESTAMP_COLUMN]).max()),
        ],
        "class_distribution": {
            "legitimate": int(counts.get(0, 0)),
            "fraud": int(counts.get(1, 0)),
            "fraud_rate": float(work[TARGET_COLUMN].mean()),
        },
        "amount_by_class": amount_by_class.to_dict(orient="index"),
        "missing_values_before_cleaning": {
            str(column): int(count) for column, count in missing.items()
        },
        "top_correlations_with_target": (
            correlation[TARGET_COLUMN]
            .drop(labels=[TARGET_COLUMN], errors="ignore")
            .abs()
            .sort_values(ascending=False)
            .head(10)
            .round(3)
            .to_dict()
        ),
        "fraud_rate_by_hour": {
            int(hour): round(float(rate), 2)
            for hour, rate in hourly["fraud_rate"].items()
        },
        "fraud_rate_by_category": {
            str(category_name): round(float(rate), 2)
            for category_name, rate in category["fraud_rate"].items()
        },
        "figures": sorted(path.name for path in output_dir.glob("*.png")),
    }
    with (output_dir / "eda_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary
