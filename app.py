"""FraudShield AI - Flask dashboard.

Pages
-----
* Overview          - dataset, model and risk summary
* Transaction Analysis - score a single transaction with explanations
* History           - persisted predictions from the SQLite database
* Model Insights    - CV/test metrics, curves and feature importance
* Behavioural Insights - customer profiles and deviation indicators

Run locally:
    python app.py
Then open http://127.0.0.1:5000
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from flask import (
    Flask,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    url_for,
)

from scripts.config import (
    BASE_DIR,
    CATEGORY_DISPLAY_NAMES,
    DATASET_DISCLAIMER,
    DATASET_LABEL,
    MERCHANT_CATEGORY_VALUES,
    MODEL_DECISION_THRESHOLD,
    MODELS_DIR,
    REPORTS_DIR,
    SOURCE_METADATA_PATH,
    STATIC_IMAGES_DIR,
    TEST_SPLIT_PATH,
    US_STATES,
    ensure_directories,
)
from scripts.database import (
    clear_history,
    delete_prediction,
    get_prediction,
    history_stats,
    init_db,
    list_predictions,
    save_prediction,
)
from scripts.predictor import FraudPredictor, PredictionError

BASE_DIR = Path(BASE_DIR)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return {} if default is None else default
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (json.JSONDecodeError, OSError):
        return {} if default is None else default


def _publish_existing_figures() -> None:
    """Make already-generated figures available even if the app starts first."""

    STATIC_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    for directory in [
        BASE_DIR / "outputs" / "eda",
        BASE_DIR / "outputs" / "evaluation",
        BASE_DIR / "outputs" / "visualizations",
    ]:
        if not directory.exists():
            continue
        for figure in directory.glob("*.png"):
            destination = STATIC_IMAGES_DIR / figure.name
            if not destination.exists():
                destination.write_bytes(figure.read_bytes())


@lru_cache(maxsize=1)
def get_predictor() -> FraudPredictor:
    return FraudPredictor()


@lru_cache(maxsize=1)
def load_test_transactions() -> pd.DataFrame:
    if not TEST_SPLIT_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(TEST_SPLIT_PATH, parse_dates=["timestamp"])


def example_transaction(kind: str = "fraud") -> dict[str, Any] | None:
    """Return a real held-out transaction replayed at today's date.

    The customer, amount, merchant and category come from the held-out test
    set; the date is moved to today so the saved end-of-training behavioural
    profile is used in the same way as a genuinely new transaction.  The
    original time of day is preserved so night-time patterns remain visible.
    """

    df = load_test_transactions()
    if df.empty:
        return None
    subset = df[df["is_fraud"] == 1] if kind == "fraud" else df[df["is_fraud"] == 0]
    if subset.empty:
        subset = df
    row = subset.sample(1, random_state=None).iloc[0]
    now = datetime.now()
    timestamp = now.replace(
        hour=int(row["timestamp"].hour),
        minute=int(row["timestamp"].minute),
        second=0,
        microsecond=0,
    )
    return {
        "customer_id": str(row["customer_id"]),
        "amount": round(float(row["amount"]), 2),
        "timestamp": timestamp.strftime("%Y-%m-%dT%H:%M"),
        "merchant": str(row["merchant"]),
        "merchant_category": str(row["merchant_category"]),
        "city": str(row["city"]),
        "state": str(row["state"]),
        "prior_txns_24h": int(row["txn_velocity_24h"]),
        "example_kind": kind,
    }


def dashboard_context() -> dict[str, Any]:
    pipeline = load_json(REPORTS_DIR / "pipeline_summary.json")
    metrics = load_json(REPORTS_DIR / "model_metrics.json")
    selection = load_json(MODELS_DIR / "model_selection.json")
    importance = load_json(REPORTS_DIR / "feature_importance.json")
    behaviour = load_json(REPORTS_DIR / "behavioural_summary.json")
    anomaly = load_json(REPORTS_DIR / "anomaly_summary.json")
    segmentation = load_json(REPORTS_DIR / "segmentation_summary.json")
    eda = load_json(BASE_DIR / "outputs" / "eda" / "eda_summary.json")
    source = load_json(SOURCE_METADATA_PATH)
    return {
        "pipeline": pipeline,
        "metrics": metrics,
        "selection": selection,
        "importance": importance,
        "behaviour": behaviour,
        "anomaly": anomaly,
        "segmentation": segmentation,
        "eda": eda,
        "source": source,
        "dataset_label": DATASET_LABEL,
        "disclaimer": DATASET_DISCLAIMER,
    }


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------
def create_app() -> Flask:
    ensure_directories()
    _publish_existing_figures()
    init_db()

    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=os.environ.get("FRAUDSHIELD_SECRET", "fraudshield-dev-key"),
        MAX_CONTENT_LENGTH=1_000_000,
        JSON_SORT_KEYS=False,
    )

    @app.context_processor
    def inject_globals() -> dict[str, Any]:
        return {
            "dataset_label": DATASET_LABEL,
            "disclaimer": DATASET_DISCLAIMER,
            "current_year": datetime.now().year,
            "model_threshold": MODEL_DECISION_THRESHOLD,
        }

    @app.template_filter("money")
    def money(value: Any) -> str:
        try:
            return f"${float(value):,.2f}"
        except (TypeError, ValueError):
            return "-"

    @app.template_filter("pct")
    def pct(value: Any, digits: int = 2) -> str:
        try:
            return f"{float(value) * 100:.{digits}f}%"
        except (TypeError, ValueError):
            return "-"

    @app.template_filter("num")
    def num(value: Any) -> str:
        try:
            return f"{int(value):,}"
        except (TypeError, ValueError):
            return "-"

    @app.template_filter("nice_datetime")
    def nice_datetime(value: Any) -> str:
        if not value:
            return "-"
        try:
            return pd.Timestamp(value).strftime("%d %b %Y, %H:%M")
        except (TypeError, ValueError):
            return str(value)

    @app.template_filter("band_class")
    def band_class(value: Any) -> str:
        return {
            "Low": "band-low",
            "Moderate": "band-moderate",
            "High": "band-high",
            "Critical": "band-critical",
        }.get(str(value), "band-low")

    # ------------------------------------------------------------------
    # Overview
    # ------------------------------------------------------------------
    @app.route("/")
    def overview():
        context = dashboard_context()
        stats = history_stats()
        recent = list_predictions(limit=6)
        pipeline = context["pipeline"]
        metrics = context["metrics"]
        best_key = metrics.get("best_model_key") or pipeline.get("selected_model")
        best_metrics = metrics.get("models", {}).get(best_key, {})
        return render_template(
            "overview.html",
            active="overview",
            stats=stats,
            recent=recent,
            best_key=best_key,
            best_metrics=best_metrics,
            **context,
        )

    # ------------------------------------------------------------------
    # Transaction analysis
    # ------------------------------------------------------------------
    def _form_context(prefill: dict[str, Any] | None = None) -> dict[str, Any]:
        try:
            predictor = get_predictor()
            customers = predictor.customers()
            cities = predictor.cities()
        except FileNotFoundError:
            customers, cities = [], []
        return {
            "active": "analyze",
            "customers": customers,
            "cities": cities,
            "categories": MERCHANT_CATEGORY_VALUES,
            "category_names": CATEGORY_DISPLAY_NAMES,
            "states": US_STATES,
            "prefill": prefill or {},
            "now_value": datetime.now().strftime("%Y-%m-%dT%H:%M"),
        }

    @app.route("/analyze", methods=["GET", "POST"])
    def analyze():
        result = None
        error = None
        prefill: dict[str, Any] = {}

        if request.method == "GET":
            example = request.args.get("example")
            if request.args.get("new") == "1":
                prefill = {"customer_id": "__new__"}
            elif example in {"fraud", "legit"}:
                prefill = example_transaction(example) or {}
        else:
            form = request.form.to_dict()
            prefill = {key: value for key, value in form.items() if value != ""}
            if form.get("customer_id") == "__new__":
                new_customer_id = str(form.get("new_customer_id") or "").strip()
                if not new_customer_id:
                    error = "Enter a customer ID or name for the new customer."
                else:
                    form["customer_id"] = new_customer_id
            if error is None:
                try:
                    result = get_predictor().predict(form)
                    result["record_id"] = save_prediction(result)
                    flash(
                        f"Transaction scored and saved as record #{result['record_id']}.",
                        "success",
                    )
                except PredictionError as exc:
                    error = str(exc)
                except FileNotFoundError:
                    error = (
                        "The trained model is missing. "
                        "Run `python -m scripts.run_pipeline`."
                    )
                except Exception as exc:  # pragma: no cover - defensive UI boundary
                    app.logger.exception("Prediction failed")
                    error = f"Could not score this transaction: {exc}"

        return render_template(
            "analyze.html",
            result=result,
            error=error,
            **_form_context(prefill),
        )

    # ------------------------------------------------------------------
    # History
    # ------------------------------------------------------------------
    @app.route("/history")
    def history():
        band = request.args.get("band") or None
        records = list_predictions(limit=200, risk_band=band)
        return render_template(
            "history.html",
            active="history",
            records=records,
            stats=history_stats(),
            selected_band=band or "",
        )

    @app.route("/history/<int:record_id>")
    def history_detail(record_id: int):
        record = get_prediction(record_id)
        if record is None:
            abort(404)
        return render_template(
            "history_detail.html",
            active="history",
            record=record,
            result=record["payload"],
        )

    @app.route("/history/<int:record_id>/delete", methods=["POST"])
    def history_delete(record_id: int):
        if delete_prediction(record_id):
            flash(f"Record #{record_id} deleted.", "success")
        else:
            flash(f"Record #{record_id} was not found.", "error")
        return redirect(url_for("history"))

    @app.route("/history/clear", methods=["POST"])
    def history_clear():
        clear_history()
        flash("Prediction history cleared.", "success")
        return redirect(url_for("history"))

    # ------------------------------------------------------------------
    # Insights
    # ------------------------------------------------------------------
    @app.route("/model-insights")
    def model_insights():
        context = dashboard_context()
        return render_template(
            "model_insights.html",
            active="model",
            **context,
        )

    @app.route("/behavioural-insights")
    def behavioural_insights():
        context = dashboard_context()
        customers = context["behaviour"].get("customer_scores", [])
        selected_customer = request.args.get("customer")
        selected_profile = None
        if selected_customer:
            profiles = load_json(REPORTS_DIR / "customer_profiles.json")
            selected_profile = profiles.get(selected_customer)
        return render_template(
            "behavioural_insights.html",
            active="behaviour",
            customers=customers,
            selected_customer=selected_customer or "",
            selected_profile=selected_profile,
            **context,
        )

    # ------------------------------------------------------------------
    # JSON API
    # ------------------------------------------------------------------
    @app.route("/api/health")
    def api_health():
        return jsonify(
            {
                "status": "ok",
                "model_present": (MODELS_DIR / "fraud_pipeline.joblib").exists(),
                "database": "ready",
                "time_utc": datetime.now(timezone.utc).isoformat(),
            }
        )

    @app.route("/api/predict", methods=["POST"])
    def api_predict():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Send a JSON object with transaction fields."}), 400
        try:
            result = get_predictor().predict(payload)
        except PredictionError as exc:
            return jsonify({"error": str(exc)}), 400
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 503
        if payload.get("save"):
            result["record_id"] = save_prediction(result)
        return jsonify(result)

    @app.route("/api/model-info")
    def api_model_info():
        try:
            return jsonify(get_predictor().model_info())
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 503

    # ------------------------------------------------------------------
    # Errors
    # ------------------------------------------------------------------
    @app.errorhandler(404)
    def not_found(_error):
        return (
            render_template(
                "error.html",
                active="",
                code=404,
                title="Page not found",
                message="The page or record you requested does not exist.",
            ),
            404,
        )

    @app.errorhandler(500)
    def server_error(_error):  # pragma: no cover - defensive
        return (
            render_template(
                "error.html",
                active="",
                code=500,
                title="Something went wrong",
                message="The server could not complete this request.",
            ),
            500,
        )

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
