"""Build report figures and cropped dashboard screenshots for the AIML report.

The script only arranges existing project outputs; it does not modify the
application or the trained artifacts.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[1]
ASSET_DIR = BASE_DIR / "report" / "assets"
SHOT_DIR = BASE_DIR / "docs" / "screenshots"

PALETTE = {
    "navy": "#0b1220",
    "ink": "#162033",
    "muted": "#667085",
    "teal": "#0f9f8f",
    "teal_soft": "#e6f7f4",
    "coral": "#e5485d",
    "coral_soft": "#fdecef",
    "amber": "#d98a17",
    "amber_soft": "#fff5e2",
    "blue": "#3f6fa8",
    "blue_soft": "#eaf1fa",
    "violet": "#6d5bd0",
    "violet_soft": "#efecfb",
    "line": "#cbd5e1",
}


def _box(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    title: str,
    detail: str = "",
    color: str = "#eaf1fa",
    edge: str = "#3f6fa8",
    title_size: float = 11.5,
    detail_size: float = 8.8,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        linewidth=1.3,
        edgecolor=edge,
        facecolor=color,
    )
    ax.add_patch(patch)
    if detail:
        ax.text(
            x + width / 2,
            y + height * 0.63,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=PALETTE["ink"],
        )
        ax.text(
            x + width / 2,
            y + height * 0.31,
            detail,
            ha="center",
            va="center",
            fontsize=detail_size,
            color=PALETTE["muted"],
            linespacing=1.2,
        )
    else:
        ax.text(
            x + width / 2,
            y + height / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=PALETTE["ink"],
        )


def _arrow(ax, x1: float, y1: float, x2: float, y2: float, color: str = "#64748b") -> None:
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=1.4,
            color=color,
        )
    )


def build_workflow() -> Path:
    fig, ax = plt.subplots(figsize=(10, 11.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(2.20, 13.20)
    ax.axis("off")

    ax.text(
        5,
        12.85,
        "Justice Chain: end-to-end workflow",
        ha="center",
        va="center",
        fontsize=17,
        fontweight="bold",
        color=PALETTE["navy"],
    )
    ax.text(
        5,
        12.45,
        "Reproducible offline training pipeline and online review dashboard",
        ha="center",
        va="center",
        fontsize=9.5,
        color=PALETTE["muted"],
    )

    stages = [
        (
            "1. Public Sparkov ZIP",
            "1,048,575 synthetic transactions · 943 customers · 6,006 frauds",
            PALETTE["blue_soft"],
            PALETTE["blue"],
        ),
        (
            "2. Customer-level sample + privacy",
            "100 customers · 126,337 rows · 545 frauds · seed 42 · direct identifiers dropped",
            PALETTE["blue_soft"],
            PALETTE["blue"],
        ),
        (
            "3. Schema validation and cleaning",
            "types, duplicates, timestamps, amounts, targets, ages, categories",
            PALETTE["blue_soft"],
            PALETTE["blue"],
        ),
        (
            "4. Prior-only feature engineering",
            "31 features · expanding amount/time/merchant/location/velocity history",
            PALETTE["teal_soft"],
            PALETTE["teal"],
        ),
        (
            "5. Stratified 80/20 split",
            "101,069 train rows (436 frauds) · 25,268 test rows (109 frauds)",
            PALETTE["teal_soft"],
            PALETTE["teal"],
        ),
        (
            "6. Five-fold CV on training data",
            "Logistic Regression · Decision Tree · Random Forest · F1 selection",
            PALETTE["teal_soft"],
            PALETTE["teal"],
        ),
        (
            "7. Frozen held-out evaluation",
            "accuracy · precision · recall · F1 · ROC-AUC · PR-AUC · confusion matrix",
            PALETTE["amber_soft"],
            PALETTE["amber"],
        ),
        (
            "8. Anomaly, behaviour and explanation",
            "Isolation Forest · K-Means segments · customer baselines · occlusion importance",
            PALETTE["amber_soft"],
            PALETTE["amber"],
        ),
        (
            "9. Persisted artifacts",
            "model pipelines · preprocessor · profiles · metrics · figures · metadata",
            PALETTE["violet_soft"],
            PALETTE["violet"],
        ),
        (
            "10. Flask review dashboard",
            "Overview · Transaction Analysis · History · Model Insights · Behavioural Insights",
            PALETTE["violet_soft"],
            PALETTE["violet"],
        ),
    ]

    top = 11.65
    height = 0.72
    gap = 0.29
    for index, (title, detail, fill, edge) in enumerate(stages):
        y = top - index * (height + gap)
        _box(ax, 0.55, y, 8.90, height, title, detail, fill, edge)
        if index < len(stages) - 1:
            _arrow(ax, 5.0, y, 5.0, y - gap + 0.01)

    fig.tight_layout()
    output = ASSET_DIR / "workflow.png"
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def build_architecture() -> Path:
    fig, ax = plt.subplots(figsize=(12.4, 7.8))
    ax.set_xlim(0, 12.4)
    ax.set_ylim(1.0, 8.6)
    ax.axis("off")

    ax.text(
        6.2,
        8.25,
        "Justice Chain: system architecture",
        ha="center",
        va="center",
        fontsize=17,
        fontweight="bold",
        color=PALETTE["navy"],
    )
    ax.text(
        6.2,
        7.86,
        "Offline model development feeds a stateless Flask scoring layer and a local audit trail",
        ha="center",
        va="center",
        fontsize=9.3,
        color=PALETTE["muted"],
    )

    # Offline panel
    ax.add_patch(
        FancyBboxPatch(
            (0.35, 1.25),
            3.55,
            6.05,
            boxstyle="round,pad=0.02,rounding_size=0.12",
            linewidth=1.1,
            edgecolor=PALETTE["line"],
            facecolor="#f8fafc",
        )
    )
    ax.text(
        2.12,
        7.02,
        "OFFLINE TRAINING PIPELINE",
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color=PALETTE["blue"],
    )
    offline = [
        ("Public Sparkov sample", "CSV + provenance metadata"),
        ("Validation and cleaning", "schema, duplicates, invalid values"),
        ("Feature engineering", "prior-only history, 31 features"),
        ("Split, CV and selection", "80/20 split · 5-fold CV"),
        ("Evaluation and analytics", "metrics, curves, anomaly, profiles"),
        ("Artifacts", "models/, outputs/, static/images/"),
    ]
    for index, (title, detail) in enumerate(offline):
        y = 6.28 - index * 0.86
        _box(ax, 0.62, y, 3.0, 0.64, title, detail, PALETTE["blue_soft"], PALETTE["blue"], 10.2, 7.7)
        if index < len(offline) - 1:
            _arrow(ax, 2.12, y, 2.12, y - 0.22)

    # Online panel
    ax.add_patch(
        FancyBboxPatch(
            (4.25, 1.25),
            7.8,
            6.05,
            boxstyle="round,pad=0.02,rounding_size=0.12",
            linewidth=1.1,
            edgecolor=PALETTE["line"],
            facecolor="#f8fafc",
        )
    )
    ax.text(
        8.15,
        7.02,
        "ONLINE SERVING LAYER",
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color=PALETTE["violet"],
    )

    _box(ax, 4.55, 5.82, 2.55, 0.70, "Browser", "Jinja pages · HTML/CSS/JS", PALETTE["violet_soft"], PALETTE["violet"], 10.2, 7.7)
    _box(ax, 7.75, 5.82, 3.95, 0.70, "Flask application", "pages, forms and JSON API", PALETTE["violet_soft"], PALETTE["violet"], 10.2, 7.7)
    _arrow(ax, 7.10, 6.17, 7.72, 6.17, PALETTE["violet"])
    _arrow(ax, 7.72, 5.99, 7.10, 5.99, PALETTE["violet"])

    _box(ax, 5.80, 4.65, 3.85, 0.72, "FraudPredictor", "validation · profile lookup · feature row", PALETTE["teal_soft"], PALETTE["teal"], 10.2, 7.7)
    _arrow(ax, 9.50, 5.80, 9.50, 5.39)

    # Saved offline artifacts are loaded by the predictor at application start-up.
    ax.plot([3.62, 4.08], [1.64, 1.64], color=PALETTE["blue"], linewidth=1.3, linestyle=(0, (4, 3)))
    ax.plot([4.08, 4.08], [1.64, 5.02], color=PALETTE["blue"], linewidth=1.3, linestyle=(0, (4, 3)))
    ax.add_patch(
        FancyArrowPatch(
            (4.08, 5.02),
            (5.78, 5.02),
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=1.3,
            linestyle=(0, (4, 3)),
            color=PALETTE["blue"],
        )
    )
    ax.text(
        4.30,
        3.20,
        "artifacts loaded at start-up",
        ha="center",
        va="center",
        fontsize=7.0,
        color=PALETTE["blue"],
        rotation=90,
    )

    _box(ax, 4.55, 3.40, 2.20, 0.80, "Random Forest", "supervised probability", PALETTE["teal_soft"], PALETTE["teal"], 10.0, 7.5)
    _box(ax, 6.88, 3.40, 2.20, 0.80, "Isolation Forest", "anomaly percentile", PALETTE["amber_soft"], PALETTE["amber"], 10.0, 7.5)
    _box(ax, 9.21, 3.40, 2.35, 0.80, "Behaviour engine", "deviation indicators", PALETTE["coral_soft"], PALETTE["coral"], 10.0, 7.5)
    _arrow(ax, 6.88, 4.63, 5.65, 4.24)
    _arrow(ax, 7.72, 4.63, 7.98, 4.24)
    _arrow(ax, 8.65, 4.63, 10.25, 4.24)

    _box(ax, 4.55, 2.15, 3.15, 0.72, "Risk scorer", "65 / 25 / 10 heuristic + escalation", PALETTE["amber_soft"], PALETTE["amber"], 10.2, 7.7)
    _box(ax, 7.95, 2.15, 3.60, 0.72, "Local explanation", "occlusion sensitivity", PALETTE["amber_soft"], PALETTE["amber"], 10.2, 7.7)
    _arrow(ax, 5.65, 3.38, 5.65, 2.90)
    _arrow(ax, 7.98, 3.38, 7.98, 2.90)
    _arrow(ax, 10.35, 3.38, 10.35, 2.90)

    _box(ax, 4.55, 1.38, 2.55, 0.52, "SQLite history", "audit trail", PALETTE["violet_soft"], PALETTE["violet"], 9.6, 7.2)
    _box(ax, 7.35, 1.38, 4.20, 0.52, "Persisted model artifacts", "joblib · JSON · profiles", PALETTE["violet_soft"], PALETTE["violet"], 9.6, 7.2)
    _arrow(ax, 6.10, 2.15, 6.10, 1.92)
    _arrow(ax, 5.65, 3.38, 5.65, 2.90)
    _arrow(ax, 7.98, 3.38, 7.98, 2.90)
    _arrow(ax, 10.35, 3.38, 10.35, 2.90)
    ax.text(
        6.24,
        2.04,
        "saved by Flask",
        ha="left",
        va="center",
        fontsize=7.0,
        color=PALETTE["violet"],
    )

    fig.tight_layout()
    output = ASSET_DIR / "architecture.png"
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def crop_screenshots() -> list[Path]:
    crops = {
        "overview": ("overview.jpeg", 0, 1120, 0),
        "overview-provenance": ("overview.jpeg", 1200, 1650, 0),
        "analyze": ("analyze.jpeg", 0, 1170, 0),
        "analyze-signals": ("analyze.jpeg", 1240, 1900, 570),
        "analyze-new": ("analyze-new-customer.jpeg", 0, 1170, 0),
        "history": ("history.jpeg", 0, 1300, 0),
        "model-insights": ("model-insights.jpeg", 0, 1120, 0),
        "behavioural-insights": ("behavioural-insights.jpeg", 0, 1160, 0),
    }
    outputs: list[Path] = []
    for name, (filename, top, bottom, left) in crops.items():
        source = SHOT_DIR / filename
        image = Image.open(source)
        width, height = image.size
        cropped = image.crop((left, min(top, height), width, min(bottom, height)))
        destination = ASSET_DIR / f"screen-{name}.png"
        cropped.save(destination, "PNG", optimize=True)
        outputs.append(destination)
    return outputs


def main() -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    workflow = build_workflow()
    architecture = build_architecture()
    screens = crop_screenshots()
    for path in [workflow, architecture, *screens]:
        print(path.relative_to(BASE_DIR), path.stat().st_size)


if __name__ == "__main__":
    main()
