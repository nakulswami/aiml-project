"""Chapter content for Justice Chain chapters 5 to 8."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "report" / "assets"
EVAL = ROOT / "outputs" / "evaluation"
VIS = ROOT / "outputs" / "visualizations"


def chapter_5(b) -> None:
    b.chapter(5, "CODE IMPLEMENTATION")

    b.section("5.1", "Project Structure")
    b.p(
        "The repository separates configuration, data preparation, feature engineering, training, "
        "evaluation, analytics, inference and the web application. Table 5.1 lists the main files and "
        "their responsibilities. The structure keeps the offline pipeline independent of Flask, which "
        "makes both parts easier to test."
    )
    b.table(
        "Main files and directories in the Justice Chain repository.",
        ["Path", "Responsibility"],
        [
            ["app.py", "Flask application factory, page routes, JSON API, error handlers and start-up artifact loading."],
            ["scripts/config.py", "Paths, random seed, split ratio, feature lists, threshold, risk weights and risk bands."],
            ["scripts/prepare_dataset.py", "Downloads the public source and creates the committed customer-level sample with provenance metadata."],
            ["scripts/data_loader.py", "Loads the CSV, enforces identifier dtypes and validates the schema."],
            ["scripts/data_cleaning.py", "Cleaning rules, canonicalisation and the cleaning report."],
            ["scripts/feature_engineering.py", "Prior-only historical features and single-row inference features."],
            ["scripts/data_splitting.py", "Stratified 80/20 split and split metadata."],
            ["scripts/train_models.py", "Preprocessor, three pipelines, five-fold CV, model selection and artifact persistence."],
            ["scripts/evaluate_models.py", "Held-out metrics, confusion matrices, ROC/PR curves and comparison charts."],
            ["scripts/anomaly_detection.py", "Isolation Forest, anomaly calibration and K-Means customer segments."],
            ["scripts/behavioural_analysis.py", "Customer profiles, behavioural deviation indicators and summary statistics."],
            ["scripts/explainability.py", "Permutation importance and local occlusion sensitivity."],
            ["scripts/risk_scoring.py", "Transparent 0-100 risk combination, bands and escalation rules."],
            ["scripts/predictor.py", "Single-transaction and batch inference using the saved artifacts."],
            ["scripts/database.py", "SQLite schema, insert, list, retrieve, delete and history statistics."],
            ["scripts/run_pipeline.py", "One-command execution of the offline stages in the correct order."],
            ["templates/, static/", "Jinja pages, CSS and JavaScript for the dashboard."],
            ["tests/", "45 pytest tests for data, features, models, risk, predictor, database and routes."],
            ["data/, models/, outputs/, docs/", "Committed sample and splits, saved artifacts, generated reports/figures and documentation."],
        ],
        [1.75, 4.45],
        font_size=8.5,
    )

    b.section("5.2", "Configuration and Reproducibility")
    b.p(
        "All experiment-level constants are defined in one module. This avoids hidden values scattered "
        "through notebooks and makes the report auditable. The most important constants are reproduced in "
        "Code 5.1."
    )
    b.code(
        "Core configuration values from scripts/config.py.",
        """RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
MODEL_DECISION_THRESHOLD = 0.50
ANOMALY_CONTAMINATION = 0.01
N_CLUSTERS = 4

RISK_WEIGHTS = {"model": 0.65, "behaviour": 0.25, "anomaly": 0.10}
RISK_THRESHOLDS = {"low": 25, "medium": 50, "high": 75}
MIN_HISTORY_FOR_BEHAVIOUR = 5""",
    )
    b.p(
        "The seed is used by the customer-level sample, the train/test split, the cross-validation folds, "
        "the classifiers and the K-Means initialisation. Paths are built with pathlib from the repository "
        "root, and the raw data path can be overridden with an environment variable. The split metadata "
        "file records the row counts, fraud counts, feature list and selection policy, so a later run can "
        "be compared with the run reported here."
    )

    b.section("5.3", "Data Loading and Cleaning")
    b.p(
        "The loader reads the committed CSV with explicit string dtypes for the identifiers and parses "
        "the timestamp. It checks that the expected columns are present, that the target contains only 0 "
        "and 1 and that no transaction identifier is duplicated. The cleaning module then applies the "
        "rules described in Chapter 3. Code 5.2 is a condensed excerpt; the full implementation also "
        "records counts for every repair."
    )
    b.code(
        "Condensed cleaning logic from scripts/data_cleaning.py.",
        """work["customer_id"] = _as_identifier(work["customer_id"])
work["transaction_id"] = _as_identifier(work["transaction_id"])
work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")

work = work.drop_duplicates(keep="first")
work = work.dropna(subset=["timestamp"])
work = work[work["amount"].between(0, 1_000_000, inclusive="right")]
work = work[work["target"].isin([0, 1])].copy()

work.loc[~work["customer_age"].between(18, 100), "customer_age"] = np.nan
work["customer_age"] = work["customer_age"].fillna(work["customer_age"].median())""",
    )
    b.p(
        "The cleaning report is written to outputs/reports/cleaning_report.json. For the committed sample "
        "the number of repaired rows is small, but the report and the tests demonstrate that the pipeline "
        "handles dirty input rather than assuming a perfect file."
    )

    b.section("5.4", "Prior-Only Feature Engineering")
    b.p(
        "Feature engineering is the most important correctness boundary in the project. The code groups "
        "rows by customer, sorts each group by timestamp, and walks through the rows in order. At row i, "
        "only indices before i are used to compute the mean, standard deviation, familiarity, distance "
        "and velocity values. The current row is added to the history only after its features have been "
        "written. Code 5.3 shows the central loop."
    )
    b.code(
        "Prior-only expanding history from scripts/feature_engineering.py.",
        """for _, group in work.groupby(CUSTOMER_ID_COLUMN, sort=False):
    indices = group.index.to_numpy()
    for position, row_index in enumerate(indices):
        history_size = position
        prior_count[row_index] = history_size

        if history_size > 0:
            previous_amounts = amounts[indices[:position]]
            prior_avg_amount[row_index] = float(np.mean(previous_amounts))
            amount_deviation_ratio[row_index] = (
                amounts[row_index] / (prior_avg_amount[row_index] + 1.0)
            )

        while (recent_timestamps
               and current_timestamp - recent_timestamps[0] > np.timedelta64(24, "h")):
            recent_timestamps.popleft()
        txn_velocity_24h[row_index] = len(recent_timestamps)
        recent_timestamps.append(current_timestamp)""",
    )
    b.p(
        "The single-row inference function mirrors the same definitions using the saved customer profile "
        "instead of a dataframe. For a new customer the profile is None, history-dependent values remain "
        "missing and the pipeline imputer handles them. This is why a new customer is not silently given "
        "a fabricated history."
    )

    b.section("5.5", "Model Training and Selection")
    b.p(
        "Each model is a scikit-learn Pipeline containing a ColumnTransformer and a classifier. The "
        "ColumnTransformer imputes and scales the 28 numeric features and imputes and one-hot encodes the "
        "3 categorical features. Because the preprocessor is inside the pipeline, it is refitted inside "
        "every cross-validation fold. Code 5.4 shows the Random Forest definition and Code 5.5 shows the "
        "selection step."
    )
    b.code(
        "Random Forest pipeline from scripts/train_models.py.",
        """"random_forest": Pipeline(steps=[
    ("preprocessor", build_preprocessor()),
    ("classifier", RandomForestClassifier(
        n_estimators=220,
        max_depth=16,
        min_samples_leaf=4,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )),
]),""",
    )
    b.code(
        "Cross-validation and model persistence from scripts/train_models.py.",
        """cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                      random_state=RANDOM_STATE)

result = cross_validate(
    pipeline, X_train, y_train, cv=cv, scoring=SCORING,
    return_train_score=True, n_jobs=-1, error_score="raise",
)

def selection_key(key):
    r = cv_results[key]
    return (r["f1"]["cv_mean"], r["recall"]["cv_mean"],
            r["roc_auc"]["cv_mean"])

best_key = max(models, key=selection_key)
joblib.dump(models[best_key], MODELS_DIR / "fraud_pipeline.joblib")""",
    )
    b.p(
        "The full training run also fits every model on the full training split and saves each pipeline. "
        "This makes the comparison in Chapter 6 reproducible without retraining, while fraud_pipeline.joblib "
        "contains only the CV-selected Random Forest used by the dashboard."
    )

    b.section("5.6", "Risk Scoring")
    b.p(
        "The risk layer is deliberately small and readable. It clips each signal to its valid range, "
        "renormalises the weights when no behavioural history exists, applies the escalation rule and "
        "returns the score, band, action, component values, weights used and an explanation of the method. "
        "Code 5.6 reproduces the core logic."
    )
    b.code(
        "Risk combination logic from scripts/risk_scoring.py.",
        """weights = dict(RISK_WEIGHTS)
if not has_behaviour_history:
    active = weights["model"] + weights["anomaly"]
    weights = {
        "model": weights["model"] / active,
        "behaviour": 0.0,
        "anomaly": weights["anomaly"] / active,
    }

weighted = (weights["model"] * probability * 100.0
            + weights["behaviour"] * behaviour
            + weights["anomaly"] * anomaly)

if probability >= decision_threshold:
    minimum = 60.0 if probability < 0.80 else 80.0
    weighted = max(weighted, minimum)

score = float(np.clip(weighted, 0.0, 100.0))
band = risk_band(score)""",
    )
    b.p(
        "The method string returned with every result states that the score is a weighted heuristic, not "
        "a calibrated probability. The dashboard displays this text beside the gauge, and the API returns "
        "it in the risk object. The escalation list records the exact reason when a minimum score is "
        "applied."
    )

    b.section("5.7", "Prediction Path and JSON API")
    b.p(
        "FraudPredictor loads the selected pipeline, the preprocessor, the Isolation Forest, the anomaly "
        "calibration, the customer profiles, the explanation background and the city lookup once during "
        "application start-up. For each request it validates the transaction, fills location and "
        "demographic defaults where appropriate, builds the 31-feature row, predicts the fraud "
        "probability, computes the anomaly percentile and behavioural score, combines the risk and "
        "optionally computes local explanations. Code 5.7 shows the Flask endpoint."
    )
    b.code(
        "The JSON prediction route in app.py.",
        """@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Send a JSON object."}), 400
    try:
        result = get_predictor().predict(payload)
    except PredictionError as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    if payload.get("save"):
        result["record_id"] = save_prediction(result)
    return jsonify(result)""",
    )
    b.p(
        "The API rejects invalid amounts, ages outside 18-100, missing cities, unknown customers when an "
        "existing customer is requested, and payloads that are not JSON objects. The response contains the "
        "normalised transaction, the model probability, the predicted class, the behaviour indicators, the "
        "anomaly percentile, the risk object, the local explanation and a disclaimer. Appendix A shows a "
        "real response captured from the running application."
    )

    b.section("5.8", "Database and Audit Trail")
    b.p(
        "Every prediction saved from the form is written to a local SQLite database. The table stores the "
        "creation time, customer identifier, transaction time, amount, merchant, category, city, state, "
        "fraud probability, predicted class, risk score, risk band, action, behaviour score, anomaly score "
        "and the complete JSON payload. Storing the payload makes it possible to reopen a historical "
        "record and see exactly what the reviewer saw at that time."
    )
    b.code(
        "Simplified schema from scripts/database.py.",
        """CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    customer_id TEXT NOT NULL,
    amount REAL NOT NULL,
    fraud_probability REAL NOT NULL,
    predicted_fraud INTEGER NOT NULL,
    risk_score REAL NOT NULL,
    risk_band TEXT NOT NULL,
    action TEXT NOT NULL,
    payload TEXT NOT NULL
);""",
    )
    b.p(
        "The History page lists records in reverse chronological order, supports filtering by risk band, "
        "opens a detail view and allows individual or bulk deletion. The database is intentionally local "
        "and disposable; deleting it does not affect the trained model or the evaluation reports."
    )

    b.section("5.9", "Dashboard Pages and Project Screenshots")
    b.p(
        "The dashboard has five pages. The Overview page summarises the dataset, the selected model and "
        "the provenance. Transaction Analysis scores an existing or new customer and displays the risk "
        "gauge, model probability, behaviour, anomaly, local explanations and the recommended action. "
        "History shows the SQLite audit trail. Model Insights presents cross-validation and held-out "
        "metrics, confusion matrices, ROC and precision-recall curves and permutation importance. "
        "Behavioural Insights presents customer profiles, deviation scores, indicator frequencies and "
        "segment summaries."
    )
    b.figure(
        ASSETS / "screen-overview.png",
        "Overview page: dataset KPIs, selected model and held-out metrics.",
        6.2,
    )
    b.p(
        "The Overview page repeats the most important numbers from the generated reports rather than "
        "hard-coding them. It shows 126,337 transactions, 100 customers, 545 frauds and a 0.43% fraud rate, "
        "together with the selected Random Forest metrics."
    )
    b.figure(
        ASSETS / "screen-overview-provenance.png",
        "Dataset provenance panel: public source, licence, committed sample and synthetic-data disclaimer.",
        6.2,
    )
    b.p(
        "A separate provenance panel records the public source, the Apache-2.0 licence, the full-source "
        "counts, the committed sample and the sampling rule. It also states in plain language that the data "
        "is synthetic and that the results are academic rather than production evidence."
    )
    b.figure(
        ASSETS / "screen-analyze.png",
        "Transaction Analysis page for an existing customer: input form, combined risk gauge, model probability and behavioural deviation.",
        6.2,
    )
    b.p(
        "The existing-customer form pre-fills the customer's home city, age and gender from the saved "
        "profile and lets the reviewer change the amount, merchant, category and time. The gauge and the "
        "three cards underneath show how the final score is assembled: the model probability carries 65%, "
        "the behavioural deviation 25% and the anomaly percentile 10%."
    )
    b.figure(
        ASSETS / "screen-analyze-signals.png",
        "Anomaly percentile, transaction details and historical baseline for the same scored transaction.",
        6.2,
    )
    b.p(
        "The lower half of the page shows the anomaly percentile, the exact transaction context, the "
        "customer's baseline and every behavioural indicator with its 0-100 severity. This is the evidence a "
        "reviewer needs in order to accept or reject the recommendation without re-running the model."
    )
    b.figure(
        ASSETS / "screen-analyze-new.png",
        "Transaction Analysis page for a new customer. The behavioural weight is removed and the model and anomaly weights are renormalised.",
        6.2,
    )
    b.p(
        "The new-customer form collects the same transaction fields but states clearly that no behavioural "
        "baseline exists. In the new-customer screenshot the model probability is 25.8%, the anomaly "
        "percentile is 76 and the combined risk is 32 (Moderate), which illustrates why the score is not "
        "simply the probability multiplied by 100."
    )
    b.figure(
        ASSETS / "screen-history.png",
        "History page: SQLite audit trail with risk-band filters and detail replay.",
        6.2,
    )
    b.figure(
        ASSETS / "screen-model-insights.png",
        "Model Insights page: selected model, held-out metrics and comparison of the three classifiers.",
        6.2,
    )
    b.figure(
        ASSETS / "screen-behavioural-insights.png",
        "Behavioural Insights page: customer profiles, mean deviation scores and indicator frequencies.",
        6.2,
    )
    b.p(
        "The pages are server-rendered with Jinja and enhanced with a small amount of JavaScript for the "
        "forms and charts. The browser console had no errors during the screenshot capture, and the pages "
        "were checked at a desktop viewport. The screenshots in this report are from the renamed Justice "
        "Chain build and contain no old project branding."
    )

    b.section("5.10", "Running the Pipeline and the Application")
    b.p(
        "The project is executed in three steps. The offline pipeline rebuilds every artifact; the Flask "
        "application serves the dashboard; pytest runs the automated checks. The commands below are the "
        "exact commands used for this report."
    )
    b.code(
        "Reproduction commands (Windows PowerShell).",
        """python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt

python -m scripts.run_pipeline
python app.py
# open http://127.0.0.1:5000

pytest -q""",
    )
    b.p(
        "The pipeline writes its progress and a summary to outputs/reports/pipeline_summary.json. The "
        "application loads models/fraud_pipeline.joblib and the supporting artifacts at start-up and "
        "fails with a clear message if the model is missing. The complete offline run on the development "
        "laptop is short enough to repeat before a demonstration."
    )

    b.section("5.11", "Automated Tests")
    b.p(
        "The test suite is part of the implementation, not an afterthought. It covers schema validation, "
        "cleaning repairs, identifier handling, the haversine distance, prior-only history, leakage "
        "controls, the stratified split, the risk weights and bands, artifact availability, metric "
        "consistency, the predictor, the database and the Flask routes. The final run produced 45 passing "
        "tests in 32.17 seconds. Chapter 6 groups the tests and discusses what they do and do not prove."
    )


def chapter_6(b) -> None:
    b.chapter(6, "TESTING AND RESULTS")

    b.section("6.1", "Testing of the Implemented System")
    b.p(
        "Testing combines automated pytest checks with manual inspection of the generated reports, the "
        "figures and the dashboard. The automated suite is organised by responsibility, as shown in Table "
        "6.1. The tests use small fixtures and temporary databases, so they do not modify the committed "
        "sample or the real audit history."
    )
    b.table(
        "Automated test groups.",
        ["Test file", "Tests", "What is verified"],
        [
            ["tests/test_data_pipeline.py", "7", "Schema, validation failures, cleaning repairs, identifiers and target handling."],
            ["tests/test_features_and_behaviour.py", "10", "Haversine distance, prior-only history, no target leakage, velocity, split overlap and behavioural flags."],
            ["tests/test_models_and_risk.py", "8", "Risk weights and bands, escalation, missing-history renormalisation, saved artifacts and metric consistency."],
            ["tests/test_predictor.py", "7", "All signal layers, new-customer scoring, invalid age/amount/customer/location and model-info contents."],
            ["tests/test_database.py", "2", "Insert/list/get/delete round-trip and risk-band filtering."],
            ["tests/test_app.py", "11", "Page rendering, 404 handling, health and model-info endpoints, valid and invalid API payloads and saved history."],
            ["Total", "45", "Full suite completed with 45 passed in 32.17 seconds."],
        ],
        [2.05, 0.65, 3.5],
        font_size=8.5,
    )
    b.p(
        "The tests deliberately check failure paths as well as happy paths. Examples include a missing "
        "required column, a target value outside {0, 1}, an invalid timestamp, an unknown customer, an "
        "amount of zero, a negative amount, a missing city and a non-object JSON body. This matters because "
        "a dashboard that only works on perfect input is not a reliable demonstration."
    )

    b.section("6.2", "Cross-Validation Results")
    b.p(
        "Table 6.2 reports the five-fold stratified cross-validation results on the training split. The "
        "Random Forest has the highest mean F1 (0.6940), the highest precision (0.7043) and the highest "
        "ROC-AUC (0.9903) and PR-AUC (0.7646). The Decision Tree has a higher recall (0.8785) but much lower "
        "precision (0.1107). Logistic Regression has the highest recall (0.9036) and the lowest precision "
        "(0.0492)."
    )
    b.table(
        "Five-fold cross-validation on the training split (mean over folds).",
        ["Model", "F1", "Recall", "Precision", "ROC-AUC", "PR-AUC", "Fit time (s)"],
        [
            ["Logistic Regression", "0.0934 +/- 0.0034", "0.9036", "0.0492", "0.9705", "0.2478", "5.00"],
            ["Decision Tree", "0.1964 +/- 0.0166", "0.8785", "0.1107", "0.9326", "0.4487", "2.45"],
            ["Random Forest (selected)", "0.6940 +/- 0.0503", "0.6858", "0.7043", "0.9903", "0.7646", "19.48"],
        ],
        [1.55, 1.2, 0.7, 0.8, 0.7, 0.65, 0.7],
        font_size=8.5,
    )
    b.p(
        "The large gap between the Random Forest and the other two models is consistent across folds: its "
        "F1 standard deviation is 0.0503, but even its lower fold is far above the other models. The "
        "Random Forest is therefore selected by the pre-declared rule (F1 first, recall then ROC-AUC as "
        "tie-breakers). No test-set number is used in this decision."
    )

    b.section("6.3", "Held-Out Test Results")
    b.p(
        "The test split contains 25,268 transactions and 109 frauds. Table 6.3 reports the metrics at the "
        "0.50 decision threshold. The Random Forest achieves accuracy 0.9973, precision 0.6721, recall "
        "0.7523, F1 0.7100, ROC-AUC 0.9910 and PR-AUC 0.8230. It correctly ranks almost all frauds above "
        "almost all legitimate transactions, and its precision is high enough that most alerts are real."
    )
    b.table(
        "Held-out test metrics at the 0.50 threshold.",
        ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"],
        [
            ["Logistic Regression", "0.9241", "0.0498", "0.9174", "0.0945", "0.9793", "0.3234"],
            ["Decision Tree", "0.9666", "0.1036", "0.8807", "0.1853", "0.9356", "0.4166"],
            ["Random Forest (selected)", "0.9973", "0.6721", "0.7523", "0.7100", "0.9910", "0.8230"],
        ],
        [1.6, 0.8, 0.85, 0.75, 0.65, 0.75, 0.75],
        font_size=8.5,
    )
    b.figure(
        EVAL / "model_comparison.png",
        "Model comparison on the held-out test set across six metrics.",
        6.0,
    )
    b.p(
        "The comparison figure makes the accuracy paradox visible. Logistic Regression has 92.41% "
        "accuracy, which sounds high, but its precision is only 4.98%: it flags 1,908 legitimate "
        "transactions to catch 100 frauds. The Decision Tree flags 831 legitimate transactions for 96 "
        "frauds. The Random Forest flags only 40 legitimate transactions while catching 82 frauds. For a "
        "review queue, that difference in false positives is decisive."
    )

    b.section("6.4", "Random Forest Confusion Matrix")
    b.p(
        "The Random Forest confusion matrix is TN = 25,119, FP = 40, FN = 27 and TP = 82. In other words, "
        "82 of 109 frauds were caught, 27 were missed, and 40 legitimate transactions were sent for "
        "review. The corresponding false-positive rate is 40 / 25,159 = 0.159%, and the false-negative rate "
        "is 27 / 109 = 24.77%."
    )
    b.table(
        "Random Forest confusion matrix on the held-out test set.",
        ["", "Predicted legitimate", "Predicted fraud"],
        [
            ["Actual legitimate", "TN = 25,119", "FP = 40"],
            ["Actual fraud", "FN = 27", "TP = 82"],
        ],
        [1.7, 2.0, 1.8],
        font_size=9.5,
    )
    b.figure(
        EVAL / "confusion_matrix_random_forest.png",
        "Confusion matrix for the selected Random Forest on 25,268 held-out transactions.",
        4.5,
    )

    b.section("6.5", "ROC and Precision-Recall Curves")
    b.p(
        "ROC-AUC measures ranking quality across all thresholds and is 0.9910 for the Random Forest. PR-AUC "
        "is more informative under extreme imbalance because it focuses on the fraud class; the Random "
        "Forest reaches 0.8230, compared with 0.3234 for Logistic Regression and 0.4166 for the Decision "
        "Tree. The curves are shown in Figure 6.3."
    )
    b.figure(
        EVAL / "roc_precision_recall_curves.png",
        "ROC curves (left) and precision-recall curves (right) for the three models on the held-out test set.",
        6.2,
    )

    b.section("6.6", "Threshold Sensitivity")
    b.p(
        "The 0.50 threshold is the configured default, not the only defensible operating point. To study "
        "the trade-off without retraining, the saved Random Forest pipeline was reloaded and its "
        "probabilities were recomputed on the test split. Table 6.5 reports the results. Lowering the "
        "threshold to 0.40 catches 93 of 109 frauds but increases false positives to 79. Raising it to "
        "0.60 improves F1 to 0.7708 and precision to 0.8916, but recall falls to 0.6789. At 0.70, precision "
        "is 0.9718 but only 69 frauds are caught."
    )
    b.table(
        "Random Forest threshold sensitivity on the held-out test set.",
        ["Threshold", "TP", "FP", "FN", "Precision", "Recall", "F1"],
        [
            ["0.30", "97", "177", "12", "0.3540", "0.8899", "0.5065"],
            ["0.40", "93", "79", "16", "0.5407", "0.8532", "0.6619"],
            ["0.50 (default)", "82", "40", "27", "0.6721", "0.7523", "0.7100"],
            ["0.60", "74", "9", "35", "0.8916", "0.6789", "0.7708"],
            ["0.70", "69", "2", "40", "0.9718", "0.6330", "0.7667"],
            ["0.80", "49", "1", "60", "0.9800", "0.4495", "0.6164"],
        ],
        [1.15, 0.65, 0.65, 0.65, 0.95, 0.8, 0.7],
        font_size=8.5,
    )
    b.p(
        "The choice of operating point depends on the relative cost of a missed fraud and a false alarm. "
        "If analyst capacity is limited, 0.60 is attractive because it reduces false positives from 40 to "
        "9 while still catching 74 frauds. If the priority is to miss as few frauds as possible, 0.40 is "
        "more appropriate. The application keeps 0.50 as the default so that the displayed metrics and the "
        "dashboard agree, and it exposes the threshold in the header so the reviewer knows the setting."
    )

    b.section("6.7", "Feature Importance")
    b.p(
        "Permutation importance was computed on a reproducible sample of 1,200 held-out transactions with "
        "three repeats, using average precision as the scoring metric. The most important feature by a "
        "wide margin is merchant_category (0.2383 +/- 0.0682), followed by is_night (0.0672 +/- 0.0272), "
        "customer_age (0.0245 +/- 0.0046), hour_deviation (0.0229 +/- 0.0098) and txn_hour (0.0178 +/- "
        "0.0062)."
    )
    b.figure(
        VIS / "feature_importance.png",
        "Permutation importance on a sample of 1,200 held-out transactions. Bars show the mean change in average precision over three repeats.",
        6.1,
    )
    b.p(
        "Permutation importance measures how much the model's performance drops when a feature is "
        "shuffled; it does not prove causation and it can understate correlated features. The dominance of "
        "merchant_category is plausible in this synthetic dataset, but it may also reflect the way Sparkov "
        "generated fraud. The project therefore reports the ranking as a property of this model and this "
        "sample, not as a universal fraud rule."
    )

    b.section("6.8", "Anomaly Detection Results")
    b.p(
        "The Isolation Forest flags 293 of 25,268 test transactions (1.16%). Of the 109 frauds, 61 are "
        "flagged (55.96%), compared with 232 of 25,159 legitimate transactions (0.92%). The mean anomaly "
        "percentile is 92.36 for frauds and 50.07 for legitimate transactions. The descriptive overlap "
        "metrics are precision 0.2082, recall 0.5596 and F1 0.3035."
    )
    b.table(
        "Isolation Forest results on the held-out test set (descriptive, not a classifier).",
        ["Metric", "Value"],
        [
            ["Flagged transactions", "293 of 25,268 (1.16%)"],
            ["Frauds flagged", "61 of 109 (55.96%)"],
            ["Legitimate transactions flagged", "232 of 25,159 (0.92%)"],
            ["Mean anomaly percentile - fraud", "92.36"],
            ["Mean anomaly percentile - legitimate", "50.07"],
            ["Overlap precision / recall / F1", "0.2082 / 0.5596 / 0.3035"],
            ["Test score quantiles p50 / p90 / p95 / p99", "50.23 / 90.31 / 95.13 / 99.11"],
        ],
        [3.0, 3.2],
        font_size=9,
    )
    b.p(
        "The anomaly detector is useful as a second opinion, especially for transactions that the "
        "supervised model scores near the threshold. It is not a fraud classifier: 232 of its 293 alerts "
        "are legitimate, and 48 frauds are not flagged. The dashboard presents the percentile with a "
        "neutral label (Typical or Unusual) and never converts it into a fraud prediction."
    )
    b.figure(
        VIS / "anomaly_scores.png",
        "Anomaly percentile distribution for fraudulent and legitimate test transactions.",
        6.0,
    )

    b.section("6.9", "Customer Segmentation Results")
    b.p(
        "K-Means produced four exploratory segments. Segment 1 contains 44 customers with relatively "
        "moderate activity (average 628 transactions) and segment 2 contains 51 highly active customers "
        "(average 1,433 transactions). Segment 0 contains 3 customers with high average amounts (352 USD) "
        "and a high night share (0.689). Segment 3 contains 2 customers with very few transactions (10.5) "
        "and the highest night share (0.806). The first two PCA components explain 34.39% and 21.52% of the "
        "variance, so the two-dimensional plot is a simplification."
    )
    b.table(
        "K-Means customer segments (exploratory).",
        ["Segment", "Customers", "Avg txns", "Avg amount", "Avg hour", "Night share", "Avg distance (km)"],
        [
            ["0", "3", "115.7", "352.01", "12.74", "0.689", "77.50"],
            ["1", "44", "628.2", "70.64", "11.62", "0.252", "75.99"],
            ["2", "51", "1,432.6", "68.68", "13.48", "0.224", "76.52"],
            ["3", "2", "10.5", "537.90", "13.60", "0.806", "77.07"],
        ],
        [0.7, 0.8, 0.85, 0.95, 0.75, 0.85, 1.0],
        font_size=8.5,
    )
    b.figure(
        VIS / "customer_segments.png",
        "K-Means customer segments projected onto the first two principal components.",
        6.0,
    )
    b.p(
        "The segments describe transaction behaviour only. They do not prove that a customer or a segment "
        "is fraudulent, and the two- and three-customer segments are too small to support general claims. "
        "They are useful for demonstrating how unsupervised learning can organise a customer portfolio "
        "and for prompting questions about unusual high-value or high-velocity customers."
    )

    b.section("6.10", "Behavioural Analysis Results")
    b.p(
        "The mean behavioural deviation score is 49.03 across the test set and 73.47 on fraud rows. "
        "Table 6.8 shows how often each indicator fired. Merchant unfamiliarity is the most common "
        "indicator (23,763 rows, including 107 fraud rows), followed by hour deviation (4,029 rows, 60 "
        "frauds), amount deviation (1,487 rows, 81 frauds), distance deviation (335 rows, 8 frauds) and "
        "velocity (2 rows, 1 fraud). A row can trigger more than one indicator."
    )
    b.table(
        "Behavioural indicator frequency on the held-out test set.",
        ["Indicator", "All rows", "Fraud rows", "Share of 109 frauds"],
        [
            ["Merchant unfamiliarity", "23,763", "107", "98.2%"],
            ["Hour deviation", "4,029", "60", "55.0%"],
            ["Amount deviation", "1,487", "81", "74.3%"],
            ["Distance deviation", "335", "8", "7.3%"],
            ["Velocity", "2", "1", "0.9%"],
        ],
        [2.05, 1.2, 1.2, 1.5],
        font_size=9,
    )
    b.p(
        "Merchant unfamiliarity is almost universal in the sample because customers frequently use new "
        "merchants, so its high fraud count does not make it a strong discriminator on its own. Amount "
        "deviation is more informative: 81 of 109 frauds trigger it. The behavioural score is best read as "
        "a collection of interpretable warning signs that supports the model, not as a replacement for it."
    )

    b.section("6.11", "Discussion of Results")
    b.p(
        "The results support four conclusions. First, the Random Forest is clearly the best of the three "
        "models on this sample: it has the highest cross-validated F1 and the highest held-out F1, "
        "precision, ROC-AUC and PR-AUC. Second, accuracy is a poor guide under extreme imbalance; the "
        "Logistic Regression's 92.41% accuracy hides a precision of 4.98%, which would overwhelm a review "
        "team. Third, the operating threshold matters as much as the model: at 0.60 the Random Forest "
        "improves F1 to 0.7708 and cuts false positives from 40 to 9, at the cost of missing 8 additional "
        "frauds relative to 0.50. Fourth, the anomaly and behaviour layers add interpretable context but "
        "are not fraud classifiers; their overlap statistics are descriptive."
    )
    b.p(
        "The feature-importance result is plausible but should be read with care. Merchant category is "
        "dominant, and night-time behaviour is second. Both are consistent with the EDA, but the synthetic "
        "data generator may have created category-specific fraud patterns that would not transfer to a "
        "real bank. The project therefore presents the ranking as a property of this dataset and model."
    )
    b.p(
        "The dashboard demonstrates the complete review workflow: a transaction is scored, the three "
        "signals are shown separately, the risk band and action are stated, local contributions are "
        "listed, and the result can be saved and replayed. This is more useful than a single probability "
        "because it lets a reviewer see why the system raised an alert and where the evidence is weak."
    )

    b.section("6.12", "Limitations of the Evaluation")
    b.p("The reported numbers are honest but limited by the data and the experimental design:")
    for item in [
        "The dataset is synthetic. Sparkov transactions are useful for teaching, but their fraud patterns may not match real card fraud.",
        "The split is a random stratified row split, not a temporal split. It measures interpolation within the same customer timelines, not generalisation to future months or entirely new customers.",
        "The test set contains only 109 frauds. A difference of a few frauds can move precision or recall by several percentage points, so the estimates carry substantial uncertainty.",
        "The model probabilities are not calibrated. A probability of 0.70 does not mean that 70% of such transactions are fraudulent; calibration curves and reliability diagrams were not produced.",
        "The risk weights (65/25/10) and the band boundaries (25/50/75) are documented heuristics chosen for the demonstration, not values learned or validated on a cost matrix.",
        "The data contains only 100 customers. Customer-level conclusions, including the K-Means segments, are based on a small sample.",
        "The local explanation is an occlusion sensitivity check, not a causal explanation. Correlated features can share or hide credit.",
        "There is no drift monitoring, no fairness analysis by demographic group and no external validation on a second dataset.",
        "The application is a local academic prototype. It has no authentication, no HTTPS, no rate limiting and no production audit controls.",
    ]:
        b.bullet(item)


def chapter_7(b) -> None:
    b.chapter(7, "CONCLUSION AND FUTURE SCOPE")

    b.section("7.1", "Project Summary and Conclusion")
    b.p(
        "Justice Chain implements a complete, reproducible credit-card fraud analytics workflow on a "
        "public synthetic dataset. The project begins with 1,048,575 source transactions, commits a "
        "100-customer sample of 126,337 transactions, validates and cleans the data, engineers 31 "
        "prior-only features, creates a stratified 80/20 split, trains three class-weighted classifiers, "
        "selects the Random Forest by five-fold cross-validation on the training split, and evaluates it "
        "once on 25,268 held-out transactions."
    )
    b.p(
        "The selected Random Forest achieves accuracy 0.9973, precision 0.6721, recall 0.7523, F1 0.7100, "
        "ROC-AUC 0.9910 and PR-AUC 0.8230 at the 0.50 threshold. Its confusion matrix is TN 25,119, FP 40, "
        "FN 27 and TP 82. The Logistic Regression and Decision Tree achieve higher recall but much lower "
        "precision, confirming that accuracy alone would give a misleading picture. The threshold analysis "
        "shows that 0.60 is a reasonable alternative when analyst capacity is limited: precision rises to "
        "0.8916 and false positives fall to 9, while recall falls to 0.6789."
    )
    b.p(
        "The unsupervised and behavioural layers add context rather than replacing the classifier. The "
        "Isolation Forest flags 1.16% of test transactions and captures 55.96% of frauds, but 232 of its "
        "293 alerts are legitimate. The behavioural score is 73.47 on fraud rows versus 49.03 overall, and "
        "amount deviation is the most discriminating indicator. The dashboard exposes each signal "
        "separately, shows local feature contributions and stores every saved score in SQLite."
    )
    b.p(
        "The most important outcome is not a single metric. It is the demonstration that a small team can "
        "build an auditable pipeline, avoid target and test leakage, evaluate a rare-event classifier "
        "honestly, and present the result to a human reviewer without pretending that a heuristic is a "
        "production probability. The project also documents what it cannot prove: the data is synthetic, "
        "the split is not temporal, the probabilities are not calibrated and the risk weights are "
        "hand-set."
    )

    b.section("7.2", "Key Contributions")
    for item in [
        "A reproducible customer-level sample and a documented provenance record for a public synthetic dataset.",
        "A prior-only feature-engineering implementation with explicit leakage tests and a single-row inference path that mirrors training.",
        "A fair comparison of three classifiers using cross-validation on the training split and a single held-out evaluation.",
        "A clear demonstration of the accuracy paradox and the precision-recall trade-off under 0.431% fraud prevalence.",
        "A transparent risk score with documented weights, renormalisation for new customers and escalation rules.",
        "An end-to-end Flask application with existing/new customer scoring, explanations, history and insight pages.",
        "A 45-test automated suite and documentation that separate measured evidence from assumptions.",
    ]:
        b.bullet(item)

    b.section("7.3", "Limitations")
    b.p(
        "The limitations in Section 6.12 apply to the project as a whole: synthetic data, a random rather "
        "than temporal split, 109 test frauds, uncalibrated probabilities, heuristic risk weights, 100 "
        "customers, local explanations that are not causal, no drift or fairness monitoring, and a local "
        "prototype without production security. These are not minor caveats; they define the boundary "
        "between an academic demonstration and a deployable fraud system."
    )

    b.section("7.4", "Possible Future Improvements")
    b.p("The project can be extended in several directions:")
    for item in [
        "Replace the random split with a time-based split and rolling retraining to measure forward generalisation.",
        "Calibrate the model probabilities with Platt scaling or isotonic regression and report reliability diagrams and Brier scores.",
        "Choose the operating threshold from an explicit cost matrix rather than a default of 0.50.",
        "Add SHAP or counterfactual explanations and compare them with the current occlusion sensitivity.",
        "Add drift monitoring for feature distributions, prediction distributions and alert rates, with automatic retraining triggers.",
        "Validate on a second public dataset or a controlled real-world dataset under an appropriate data-use agreement.",
        "Add graph features based on merchant-customer networks and, if legally available, device or channel signals.",
        "Move from a local SQLite file to PostgreSQL, add authentication and role-based access, and store immutable audit logs.",
        "Containerise the pipeline and application, add continuous integration and maintain a model registry with versioned artifacts.",
        "Add a human feedback loop so that analyst decisions become labels for future evaluation and active learning.",
        "Perform fairness and privacy reviews, including subgroup error analysis and privacy-preserving training where required.",
        "Turn the local Flask server into a monitored service with HTTPS, rate limiting, structured logging and alerting.",
    ]:
        b.bullet(item)

    b.section("7.5", "Conclusion")
    b.p(
        "Justice Chain shows that a well-scoped AIML project can cover the full path from raw public data "
        "to an interactive review tool while remaining honest about its limits. The Random Forest is a "
        "strong model on this synthetic sample, but the project's real value is the discipline around it: "
        "a reproducible sample, causal feature engineering, a clean train/test boundary, metrics that suit "
        "rare events, separate anomaly and behaviour signals, a documented risk heuristic, automated tests "
        "and a user interface that explains itself. These practices transfer directly to a more realistic "
        "fraud-detection setting, where the data, the costs and the regulatory requirements would be much "
        "harder."
    )


def chapter_8(b) -> None:
    b.chapter(8, "APPENDIX/REFERENCES")

    b.section("8.1", "References")
    references = [
        "Kartik Shenoy. Credit Card Fraud Detection (Sparkov synthetic dataset). Kaggle, 2020. https://www.kaggle.com/datasets/kartik2112/fraud-detection",
        "Santosh Kumar. Credit Card Fraud Transactions (public mirror). Hugging Face Datasets. https://huggingface.co/datasets/santosh3110/credit_card_fraud_transactions",
        "L. Breiman. Random Forests. Machine Learning, vol. 45, no. 1, pp. 5-32, 2001.",
        "F. T. Liu, K. M. Ting and Z.-H. Zhou. Isolation Forest. Proceedings of the 8th IEEE International Conference on Data Mining (ICDM), pp. 413-422, 2008.",
        "F. Pedregosa et al. Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, vol. 12, pp. 2825-2830, 2011.",
        "C. R. Harris et al. Array Programming with NumPy. Nature, vol. 585, pp. 357-362, 2020.",
        "W. McKinney. Data Structures for Statistical Computing in Python. Proceedings of the 9th Python in Science Conference, pp. 56-61, 2010.",
        "J. D. Hunter. Matplotlib: A 2D Graphics Environment. Computing in Science and Engineering, vol. 9, no. 3, pp. 90-95, 2007.",
        "M. L. Waskom. Seaborn: Statistical Data Visualization. Journal of Open Source Software, vol. 6, no. 60, 3021, 2021.",
        "A. Dal Pozzolo, O. Caelen, Y.-A. Le Borgne, S. Waterschoot and G. Bontempi. Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy. IEEE Transactions on Neural Networks and Learning Systems, vol. 29, no. 8, pp. 3784-3797, 2018.",
        "S. M. Lundberg and S.-I. Lee. A Unified Approach to Interpreting Model Predictions. Advances in Neural Information Processing Systems (NeurIPS), 2017.",
        "Pallets Projects. Flask Documentation. https://flask.palletsprojects.com/ (accessed December 2026).",
        "Chitkara University. Artificial Intelligence and Machine Learning (24CSE0316), B.E. Computer Science and Engineering, June-December 2026. Course material.",
    ]
    for index, item in enumerate(references, start=1):
        b.reference(index, item)

    b.section("8.2", "Appendix A - Example API Response")
    b.p(
        "The following response was captured from the running application for a new customer, "
        "REPORT-DEMO-001, with a 780.00 USD online electronics transaction in Austin, Texas. The customer "
        "has no history, so the behavioural weight is removed and the model and anomaly weights are "
        "renormalised. The model probability is 0.28117, the anomaly percentile is 83.3, and the combined "
        "risk is 35.5 (Moderate). The complete JSON is stored in report/api_example.json."
    )
    b.code(
        "Abridged real response from POST /api/predict.",
        """{
  "customer_type": "new",
  "prediction": {
    "fraud_probability": 0.28117,
    "predicted_fraud": false,
    "decision_threshold": 0.5,
    "model_name": "Random Forest"
  },
  "anomaly": {"score": 83.3, "flagged": false, "raw_score": 0.407825},
  "behaviour": {"score": 0.0, "has_history": false, "indicators": []},
  "risk": {
    "score": 35.5,
    "band": "Moderate",
    "action": "Monitor",
    "weights_used": {"model": 0.8667, "behaviour": 0.0, "anomaly": 0.1333},
    "method": "New customer: no behavioural baseline. Model probability
               (86.7%) and anomaly percentile (13.3%) are reweighted."
  },
  "explanation": {
    "baseline_probability": 0.28117,
    "top_contributions": [
      {"feature": "amount_log", "direction": "increases risk",
       "probability_change": 0.142191},
      {"feature": "amount", "direction": "increases risk",
       "probability_change": 0.126979},
      {"feature": "prior_txn_count", "direction": "increases risk",
       "probability_change": 0.051651}
    ]
  },
  "disclaimer": "Academic prototype trained on a public synthetic dataset.
                 Not a production fraud decision."
}""",
    )
    b.p("The request can be reproduced from PowerShell with the following command:")
    b.code(
        "PowerShell request for the JSON API.",
        """$body = @{
  customer_id = "REPORT-DEMO-001"
  amount = 780.00
  timestamp = "2026-12-01T09:30:00"
  merchant = "Northline Electronics"
  merchant_category = "shopping_net"
  city = "Austin"; state = "TX"
  customer_age = 29; gender = "F"
  prior_txns_24h = 0
} | ConvertTo-Json

Invoke-RestMethod -Uri http://127.0.0.1:5000/api/predict `
  -Method Post -ContentType "application/json" -Body $body""",
    )

    b.section("8.3", "Appendix B - Artifact Inventory")
    b.p(
        "The report is generated from the following artifacts. Keeping the list explicit makes it "
        "possible to trace every number back to a file."
    )
    b.table(
        "Generated artifacts used in this report.",
        ["Artifact", "Contents"],
        [
            ["models/fraud_pipeline.joblib", "Selected Random Forest pipeline, including the fitted preprocessor."],
            ["models/preprocessor.joblib", "Fitted ColumnTransformer used by the anomaly and explanation stages."],
            ["models/isolation_forest.joblib", "Fitted Isolation Forest."],
            ["models/anomaly_calibration.joblib", "Calibration values for the anomaly percentile."],
            ["models/customer_profiles.joblib", "Per-customer behavioural baselines built from the training split."],
            ["data/splits/split_metadata.json", "Seed, split sizes, fraud counts, feature list and selection policy."],
            ["outputs/reports/model_metrics.json", "Held-out metrics, confusion matrices and classification reports."],
            ["outputs/reports/cv_results.json", "Five-fold cross-validation means and standard deviations."],
            ["outputs/reports/anomaly_summary.json", "Isolation Forest flags, overlap statistics and score quantiles."],
            ["outputs/reports/segmentation_summary.json", "K-Means cluster summary and PCA variance."],
            ["outputs/reports/behavioural_summary.json", "Behavioural score means and indicator frequencies."],
            ["outputs/reports/feature_importance.json", "Permutation importance values and method description."],
            ["outputs/reports/pipeline_summary.json", "Dataset summary, split summary and pipeline metadata."],
            ["outputs/eda/, outputs/evaluation/, outputs/visualizations/", "All figures used in Chapters 3 and 6."],
            ["report/api_example.json", "Real API response used in Appendix A."],
        ],
        [2.4, 3.8],
        font_size=8.5,
    )

    b.section("8.4", "Appendix C - Ethical and Data-Use Statement")
    b.p(
        "This project uses a public synthetic dataset. The transactions, customers, merchants and "
        "locations were generated by Sparkov and do not represent real people or real bank accounts. "
        "Direct identifiers from the original file were dropped before the sample was committed, and the "
        "project does not attempt to re-identify any individual. The application runs locally, does not "
        "transmit transaction data to a third party and stores only the data submitted in the demonstration "
        "form."
    )
    b.p(
        "The model and the risk score are academic artefacts. They must not be used to deny a payment, "
        "label a person as a fraudster or make a credit, employment or legal decision. The reported "
        "metrics describe performance on a synthetic sample and are not evidence of production "
        "suitability. Any real deployment would require representative data, calibration, cost-sensitive "
        "threshold selection, fairness analysis, human oversight, security controls and compliance with "
        "applicable financial and privacy regulations."
    )
    b.p(
        "The source dataset is distributed under the Apache-2.0 licence as declared by the public mirror. "
        "The project code is provided for academic use. The names of the students and the project guide "
        "are included only for the course submission."
    )
