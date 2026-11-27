# Architecture

## System context

```mermaid
flowchart LR
    A[Public Sparkov zip<br/>Hugging Face mirror] --> B[prepare_dataset.py]
    B --> C[(data/raw/<br/>100-customer CSV)]
    C --> D[data_loader.py<br/>validation]
    D --> E[data_cleaning.py]
    E --> F[feature_engineering.py<br/>prior-only features]
    F --> G[data_visualization.py<br/>EDA]
    F --> H[data_splitting.py<br/>stratified train/test]
    H --> I[train_models.py<br/>5-fold CV]
    I --> J[evaluate_models.py<br/>held-out test]
    I --> K[anomaly_detection.py<br/>Isolation Forest + K-Means]
    H --> L[behavioural_analysis.py<br/>profiles + indicators]
    I --> M[explainability.py<br/>global + local]
    J --> N[(outputs/reports<br/>metrics, figures)]
    K --> N
    L --> N
    M --> N
    I --> O[(models/<br/>pipelines, profiles)]
    N --> P[Flask dashboard]
    O --> P
    P --> Q[(SQLite<br/>prediction history)]
```

## Offline pipeline

`python -m scripts.run_pipeline` runs ten stages:

1. **Load & validate** — reads the committed sample, checks required columns, target values,
   timestamps, duplicates and missingness; writes `outputs/reports/data_validation.json`.
2. **Clean** — removes duplicates and invalid timestamps/amounts/targets, canonicalises categories,
   imputes impossible ages/populations, strips the merchant prefix; writes a cleaning report.
3. **Engineer features** — adds calendar, distance and expanding-history features. History is
   strictly prior-only.
4. **EDA** — class distribution, amount, missing values, correlations, categories, fraud by hour and
   category, customer counts, monthly trend and distance.
5. **Split** — stratified 80/20; the test set is frozen for final evaluation.
6. **Train** — fits three pipelines with 5-fold stratified CV on the training split; selects by CV
   F1 (recall, then ROC-AUC tie-breakers); refits all models on the full training split.
7. **Evaluate** — computes accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrices and
   curves for every model on the untouched test set.
8. **Anomaly & segmentation** — fits Isolation Forest (contamination 1%) and exploratory K-Means
   (4 segments) on training data.
9. **Behavioural profiles** — builds one baseline per customer from the training split and
   summarises indicator frequencies on the test split.
10. **Explainability** — permutation importance on a test sample and a median/mode background for
    local occlusion explanations; copies figures to `static/images/`.

## Online request flow

```mermaid
sequenceDiagram
    participant U as Browser
    participant F as Flask
    participant P as FraudPredictor
    participant M as RandomForest
    participant B as Behaviour engine
    participant A as IsolationForest
    participant D as SQLite

    U->>F: POST /analyze (form)
    F->>P: predict(transaction)
    P->>P: validate + fill profile/city lookups
    P->>P: build_inference_features (prior-only)
    P->>M: predict_proba(features)
    M-->>P: fraud probability
    P->>A: score_samples(transformed features)
    A-->>P: anomaly percentile
    P->>B: analyze_behaviour(transaction, profile)
    B-->>P: score + indicators
    P->>P: combine_risk(65/25/10)
    P->>P: explain_prediction (occlusion)
    P-->>F: full result
    F->>D: save prediction
    F-->>U: result page
```

### New-customer path

The form and `/api/predict` accept any `customer_id`. If the ID is not present in
`models/customer_profiles.joblib`, `FraudPredictor` treats it as a new customer:

- no behavioural baseline is loaded, so `analyze_behaviour` returns `has_history=False`;
- history-dependent features stay missing and are handled by the fitted imputer;
- `combine_risk` sets the behavioural weight to zero and renormalises the model/anomaly weights to
  86.7%/13.3%;
- optional `customer_age` (18–100) and `gender` (`F`/`M`) can be supplied; otherwise the inference
  defaults are age 35 and unknown gender.

The form shows this path as **New customer (no history)** and sends a synthetic `__new__` selector
value plus the real ID in `new_customer_id`; the Flask route maps it before calling the predictor.

## Module responsibilities

| Module | Responsibility |
| --- | --- |
| `scripts/config.py` | Paths, schema, feature lists, categories, thresholds, risk weights |
| `scripts/prepare_dataset.py` | Download-agnostic sampling/curation from the public zip or CSV |
| `scripts/data_loader.py` | Typed CSV loading, schema validation, dataset facts |
| `scripts/data_cleaning.py` | Auditable repairs and canonicalisation |
| `scripts/feature_engineering.py` | Prior-only training features and single-row inference features |
| `scripts/data_visualization.py` | EDA figures and summary JSON |
| `scripts/data_splitting.py` | Stratified split and split metadata |
| `scripts/train_models.py` | Preprocessor, model definitions, CV, selection, persistence |
| `scripts/evaluate_models.py` | Held-out metrics, matrices, curves, comparison |
| `scripts/anomaly_detection.py` | Isolation Forest, percentile calibration, K-Means segments |
| `scripts/behavioural_analysis.py` | Customer profiles, indicators, test summary |
| `scripts/risk_scoring.py` | Transparent combined score and bands |
| `scripts/explainability.py` | Global permutation importance and local occlusion |
| `scripts/predictor.py` | Artifact loading, validation, single/batch inference |
| `scripts/database.py` | SQLite history CRUD and stats |
| `scripts/run_pipeline.py` | Orchestration, summaries and static asset publication |
| `app.py` | Flask app factory, pages, JSON API, error handling |

## Artifact layout

| Path | Contents |
| --- | --- |
| `models/fraud_pipeline.joblib` | Selected end-to-end pipeline (preprocessor + classifier) |
| `models/{logistic_regression,decision_tree,random_forest}.joblib` | All trained comparison models |
| `models/preprocessor.joblib` | Fitted preprocessing transformer |
| `models/isolation_forest.joblib` | Anomaly detector |
| `models/anomaly_calibration.joblib` | Training anomaly-score distribution |
| `models/customer_profiles.joblib` | Per-customer behavioural baselines |
| `models/explanation_background.json` | Median/mode values for occlusion |
| `outputs/reports/*.json` | Validation, cleaning, CV, metrics, anomaly, behaviour, importance, pipeline summary |
| `outputs/{eda,evaluation,visualizations}/*.png` | Figures |
| `static/images/*.png` | Figures served by Flask |
| `instance/fraudshield.db` | Local prediction history (ignored by Git) |

## Design decisions

- **Customer-level sampling** preserves full history, unlike random row sampling.
- **Prior-only expanding features** prevent target/future leakage without dropping early rows.
- **Class weights instead of SMOTE before splitting** avoid synthetic fraud examples crossing the
  train/test boundary.
- **CV-only model selection** keeps the test set untouched until final evaluation.
- **Separate risk heuristic** keeps the model probability visible and auditable rather than hiding
  it inside a single opaque score.
- **SQLite** keeps the demo self-contained and reproducible without an external service.
