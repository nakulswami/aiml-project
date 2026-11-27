# Model card — FraudShield AI

## Model details

| Item | Value |
| --- | --- |
| Task | Binary credit-card fraud detection |
| Selected model | Random Forest (`n_estimators=220`, `max_depth=16`, `min_samples_leaf=4`, `class_weight="balanced_subsample"`) |
| Compared models | Logistic Regression (`liblinear`, balanced), Decision Tree (`max_depth=8`, balanced) |
| Features | 31 (28 numeric, 3 categorical); prior-only history |
| Preprocessing | Median imputation + scaling for numeric; most-frequent imputation + one-hot for categorical |
| Decision threshold | 0.50 |
| Selection | 5-fold stratified CV on the training split; F1 primary, recall tie-break, ROC-AUC second |
| Training rows | 101,069 (436 frauds) |
| Test rows | 25,268 (109 frauds) |
| Random state | 42 |
| Dataset | Public synthetic Sparkov sample (100 customers) |

## Intended use

Academic demonstration of an end-to-end fraud analytics workflow: data provenance, leakage-safe
feature engineering, model comparison, behavioural analytics, explainability and a review dashboard.
Suitable for coursework, vivas, portfolio review and learning.

## Out-of-scope use

- Real credit, account-blocking or law-enforcement decisions.
- Production banking, payments or compliance.
- Claims that the model detects real fraud or generalises to real customer populations.
- Using the 0–100 risk score as a calibrated probability.

## Performance (held-out test set)

| Metric | Random Forest | Logistic Regression | Decision Tree |
| --- | ---: | ---: | ---: |
| Accuracy | 0.9973 | 0.9241 | 0.9666 |
| Precision | 0.6721 | 0.0498 | 0.1036 |
| Recall | 0.7523 | 0.9174 | 0.8807 |
| F1 | 0.7100 | 0.0945 | 0.1853 |
| ROC-AUC | 0.9910 | 0.9793 | 0.9356 |
| PR-AUC | 0.8230 | 0.3234 | 0.4166 |

Random Forest confusion matrix: TN 25,119 · FP 40 · FN 27 · TP 82.

Cross-validation (training only) for the selected model: F1 0.6940 ± 0.0503, recall 0.6858,
precision 0.7043, ROC-AUC 0.9903, PR-AUC 0.7646.

## Training data

Public synthetic Sparkov transactions. The committed sample contains 126,337 transactions from
100 customers, 545 frauds (0.431%), spanning 2019-01-01 to 2020-03-10. The source is synthetic;
no real bank records or direct identifiers are included. See `data/raw/README.md`.

## Evaluation protocol

- The 80/20 split is stratified and created once.
- The test set is never used for imputation, scaling, one-hot fitting, CV, threshold tuning or model
  selection.
- Historical features at row *t* use only rows before *t* for that customer.
- All three models are trained on the full training split after CV; the CV winner is deployed.
- Metrics are computed at a fixed 0.50 threshold and reported without post-hoc tuning.

## Limitations and risks

- **Synthetic data:** performance does not transfer automatically to real fraud.
- **Small customer base:** 100 customers; rare behaviours are under-represented.
- **Random transaction holdout:** not a future-period evaluation; temporal drift is not measured.
- **Class imbalance:** fraud is 0.431%; accuracy is misleading, and precision/recall trade-offs
  matter more than headline accuracy.
- **Missing signals:** no device, IP, chargeback, merchant-risk or payment-method data.
- **New customers:** a customer outside the 100 sampled profiles has no behavioural baseline. Age
  defaults to 35 and gender to `Unknown` unless supplied; model/anomaly weights are renormalised to
  86.7%/13.3%. This cold-start path is a fallback, not evidence that the customer is safe.
- **Heuristic risk score:** weights (65/25/10) are a design choice, not a learned calibration.
- **Explanations:** permutation importance is model-specific; occlusion sensitivity is local and
  not causal.
- **No production hardening:** no authentication, rate limiting, monitoring or fairness audit.

## Ethical considerations

- Clearly label the data and results as synthetic in any presentation.
- Keep a human in the loop for high-risk cases; do not auto-block accounts.
- Do not infer sensitive attributes or use the model to profile real individuals.
- Report false positives and false negatives, not only accuracy.
- Follow the dataset licence and attribution requirements.

## Maintenance

Re-run `python -m scripts.run_pipeline` after changing data, features or hyperparameters. The
pipeline rewrites models, reports and dashboard figures. Run `python -m pytest -q` before publishing
changes.
