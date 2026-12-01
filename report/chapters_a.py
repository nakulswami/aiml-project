"""Chapter content for Justice Chain chapters 1 to 4.

The functions receive the ReportBuilder instance from ``build_report.py`` and
add headings, paragraphs, tables and figures in document order.  All numbers
come from the generated artifacts under ``outputs/`` and ``models/``.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EDA = ROOT / "outputs" / "eda"
ASSETS = ROOT / "report" / "assets"


def chapter_1(b) -> None:
    b.chapter(1, "INTRODUCTION")

    b.section("1.1", "Background")
    b.p(
        "Digital payment systems process very large numbers of card transactions every day. "
        "The same convenience that makes card payments attractive also creates opportunities for "
        "fraud: stolen card numbers, card-not-present purchases, account takeover and spending that "
        "deviates sharply from a customer's normal behaviour. A fraud analyst therefore faces a "
        "difficult prioritisation problem: only a very small fraction of transactions is fraudulent, "
        "but a missed fraud causes a direct financial loss and damages customer trust, while a false "
        "alarm consumes analyst time and delays a legitimate purchase."
    )
    b.p(
        "Traditional rule engines encode fixed conditions such as \"flag every transaction above a "
        "fixed amount\" or \"block every transaction at 3 a.m.\". Such rules are easy to explain, but "
        "they are brittle. Fraud patterns change, customer behaviour differs, and a static rule can "
        "produce a large number of false positives. Machine learning offers a data-driven alternative: "
        "a supervised classifier can combine amount, time, location, merchant and historical behaviour "
        "into a fraud probability, while an unsupervised anomaly detector can highlight transactions "
        "that do not resemble the training population. Neither signal is perfect. Both must be "
        "presented to a human reviewer together with their limitations."
    )
    b.p(
        "Justice Chain is an academic AIML project that implements this workflow end to end. It starts "
        "from a public synthetic credit-card dataset, builds a reproducible customer-level sample, "
        "engineers prior-only behavioural features, trains and compares three classifiers, evaluates "
        "them on an untouched test set, adds unsupervised anomaly detection and exploratory customer "
        "segmentation, and serves the results through a Flask dashboard with SQLite history and local "
        "explanations. The name reflects the central idea of the project: every alert should be "
        "traceable to evidence, and every component should be documented well enough to be audited."
    )
    b.p(
        "The project brings together several topics from the Artificial Intelligence and Machine "
        "Learning course: supervised classification, unsupervised learning, feature engineering, "
        "model selection, class-imbalance handling, evaluation metrics, explainability and deployment. "
        "It is deliberately built as a complete system rather than a notebook-only experiment, so that "
        "the gap between an offline model and an online review tool can be studied directly."
    )

    b.section("1.2", "Problem Statement")
    b.p(
        "Given a card transaction and the customer's earlier transactions, the system must estimate the "
        "probability that the transaction is fraudulent, combine that probability with behavioural and "
        "anomaly evidence, assign a risk band, and present the result with human-readable reasons. The "
        "same system must also allow a brand-new customer with no history to be scored without "
        "pretending that a behavioural baseline exists."
    )
    b.p(
        "The problem is difficult for five reasons. First, fraud is extremely rare in the sampled data: "
        "545 frauds out of 126,337 transactions (0.431%). A model that predicts \"legitimate\" for every "
        "row already achieves 99.57% accuracy, so accuracy alone is misleading. Second, historical "
        "features must use only transactions that occurred before the current row; a random row-level "
        "sample would destroy the customer timeline and introduce temporal leakage. Third, the public "
        "dataset does not contain device, IP, channel or payment-method fields, so the project must not "
        "invent them. Fourth, a reviewer needs explanations, not only a score. Fifth, any reported "
        "metric must be reproducible from committed code and saved artifacts."
    )
    b.p(
        "The project addresses these issues with a customer-level sample, expanding prior-only feature "
        "engineering, a stratified train/test split, cross-validation on the training split only, an "
        "untouched held-out test set, class-weighted models, separate anomaly and behaviour signals, and "
        "a documented risk heuristic. The test set is never used to choose the model, tune the threshold "
        "or fit the preprocessor."
    )

    b.section("1.3", "Objectives of the Project")
    b.p("The project has the following objectives:")
    objectives = [
        "Build a reproducible customer-level sample from the public synthetic Sparkov credit-card dataset, preserving complete per-customer transaction history.",
        "Validate and clean the data with explicit rules for identifiers, timestamps, amounts, target values, ages, locations and categorical fields.",
        "Engineer a leakage-safe feature set that describes amount, time, location, merchant familiarity, velocity and deviation from each customer's prior behaviour.",
        "Train and compare Logistic Regression, Decision Tree and Random Forest classifiers with class-imbalance handling.",
        "Select the deployed model by five-fold stratified cross-validation on the training split only, and evaluate every model on an untouched test set.",
        "Add unsupervised anomaly detection and exploratory customer segmentation as supporting review signals rather than fraud labels.",
        "Design a transparent 0-100 risk score, document its weights and escalation rules, and expose every component to the reviewer.",
        "Build a Flask dashboard and JSON API with existing-customer and new-customer scoring, local explanations, SQLite prediction history and model/behaviour insight pages.",
        "Verify the implementation with automated tests and state the limitations of the data and evaluation honestly.",
    ]
    for index, item in enumerate(objectives, start=1):
        b.numbered(index, item)

    b.section("1.4", "Scope and Contributions")
    b.p(
        "The scope of the project is an offline, reproducible machine-learning pipeline plus a local "
        "web application for academic demonstration. The application runs on the developer machine and "
        "uses a committed synthetic sample; it does not connect to a bank, a payment network or a real "
        "customer database. It does not block payments, authenticate users or make production credit "
        "decisions. These boundaries are stated in the dashboard and in the project documentation."
    )
    b.p("Within that scope, the main contributions are:")
    for item in [
        "A reproducible data pipeline with a fixed random seed, saved split metadata and generated reports for every stage.",
        "A prior-only feature-engineering design that avoids using the current or future transactions when describing history.",
        "An honest model comparison that reports precision, recall, F1, ROC-AUC, PR-AUC and confusion matrices instead of relying on accuracy.",
        "A separate anomaly, behaviour and risk layer that keeps the supervised probability as the primary signal and labels the combined score as a heuristic.",
        "A working Flask application with audit history, model insights, behavioural insights and local occlusion explanations.",
        "A test suite of 45 automated tests covering data validation, leakage controls, model artifacts, risk scoring, the predictor, the database and the web routes.",
        "Documentation of data provenance, model limitations and ethical constraints so that the results are not mistaken for production evidence.",
    ]:
        b.bullet(item)

    b.section("1.5", "Organisation of the Report")
    b.p(
        "Chapter 2 describes the hardware, software and programming environment and analyses functional "
        "and non-functional requirements. Chapter 3 documents the dataset, cleaning, feature engineering, "
        "split and exploratory analysis. Chapter 4 explains the methodology, algorithms, evaluation "
        "metrics, anomaly and behaviour layers, risk scoring and system architecture. Chapter 5 presents "
        "the implementation with code excerpts, project structure, dashboard screenshots and execution "
        "commands. Chapter 6 reports testing and results, including cross-validation, held-out metrics, "
        "threshold sensitivity, feature importance, anomaly overlap, segmentation and behavioural "
        "statistics. Chapter 7 concludes the report and discusses limitations and future scope. Chapter 8 "
        "lists references and supporting appendices."
    )


def chapter_2(b) -> None:
    b.chapter(2, "SOFTWARE AND HARDWARE REQUIREMENTS")

    b.section("2.1", "Hardware Requirements")
    b.p(
        "The complete pipeline runs on a CPU; no GPU is required. The measurements in this report were "
        "produced on the development laptop listed in Table 2.1. The dataset sample and all generated "
        "artifacts together occupy well under one gigabyte, so storage is not a constraint."
    )
    b.table(
        "Hardware configuration used for development and minimum practical requirements.",
        ["Component", "Configuration used", "Minimum practical requirement"],
        [
            ["Processor", "13th Gen Intel Core i5-13450HX, 10 cores / 16 logical processors", "4-core x86-64 processor"],
            ["Memory", "16 GB RAM", "8 GB RAM"],
            ["Storage", "Approximately 1 GB free for code, data, models and outputs", "2 GB free"],
            ["Graphics", "Integrated GPU; CPU-only training", "Not required"],
            ["Display", "1920 x 1080", "1280 x 720"],
            ["Operating system", "Windows 11 Home Single Language", "Windows 10/11, Linux or macOS"],
            ["Network", "Needed only for the initial public dataset download", "Optional after the sample is committed"],
        ],
        [1.35, 2.85, 2.0],
        font_size=9,
    )
    b.p(
        "The Random Forest is the most expensive component. Its mean five-fold fit time was 19.48 "
        "seconds on this machine, compared with 5.00 seconds for Logistic Regression and 2.45 seconds "
        "for the Decision Tree. These times are small enough that the full experiment can be repeated "
        "during a demonstration."
    )

    b.section("2.2", "Software Requirements")
    b.p(
        "The application is written in Python and uses only open-source libraries. Table 2.2 records the "
        "exact versions used to generate the reported results. Pinning versions is important because "
        "scikit-learn and pandas occasionally change default behaviour between releases."
    )
    b.table(
        "Software and library versions used in the project.",
        ["Category", "Software / library", "Version", "Purpose"],
        [
            ["Language", "Python", "3.12.5", "Pipeline, application and tests"],
            ["Web framework", "Flask", "3.1.3", "Dashboard routes and JSON API"],
            ["Data", "pandas", "3.1.1", "Tabular loading, cleaning and aggregation"],
            ["Data", "NumPy", "2.5.5", "Numerical arrays and vectorised operations"],
            ["Machine learning", "scikit-learn", "1.6.1", "Preprocessing, models, CV and metrics"],
            ["Visualisation", "Matplotlib", "3.11.2", "EDA and evaluation figures"],
            ["Visualisation", "seaborn", "0.13.2", "Heatmaps and distribution plots"],
            ["Persistence", "joblib", "1.6.0", "Saved pipelines, profiles and calibration"],
            ["Database", "sqlite3 (standard library)", "Python 3.12", "Local prediction history"],
            ["Testing", "pytest", "9.2.0", "Automated test suite"],
            ["Images", "Pillow", "12.3.0", "Report figure preparation"],
            ["Tools", "Git, VS Code, PowerShell, Chrome/Edge, Microsoft Word", "Current stable", "Version control, editing, shell, UI checks and report export"],
        ],
        [1.15, 2.1, 0.95, 2.0],
        font_size=8.5,
    )

    b.section("2.3", "Programming Language, Libraries and Tools")
    b.p(
        "Python was chosen because it provides a mature scientific stack and keeps the offline pipeline, "
        "the web application and the tests in one language. The project uses a virtual environment and a "
        "requirements file so that the environment can be recreated. The main libraries are used as "
        "follows:"
    )
    for item in [
        "pandas and NumPy handle loading, validation, cleaning, feature engineering and aggregation.",
        "scikit-learn provides ColumnTransformer, SimpleImputer, StandardScaler, OneHotEncoder, the three classifiers, StratifiedKFold, cross_validate, IsolationForest, KMeans, PCA and all evaluation metrics.",
        "joblib stores the fitted pipeline, the preprocessor, the anomaly model, the calibration object and the customer profiles.",
        "Flask serves the five dashboard pages and the JSON endpoints; Jinja templates render the interface.",
        "SQLite stores the audit trail of predictions in a local file that can be deleted and recreated.",
        "Matplotlib and seaborn generate the EDA and evaluation figures; pytest verifies the pipeline and the application.",
    ]:
        b.bullet(item)
    b.p(
        "The code is organised as a small package (scripts) plus a Flask application (app.py), templates "
        "and static assets. All paths are built with pathlib, so the project is not tied to one operating "
        "system. A single configuration module holds the random seed, split ratio, decision threshold, "
        "risk weights, risk bands and feature lists."
    )

    b.section("2.4", "Requirements Analysis and Feasibility")
    b.p("The functional requirements describe what the system must do. They are summarised in Table 2.3.")
    b.table(
        "Functional requirements of the Justice Chain prototype.",
        ["ID", "Requirement", "Acceptance criterion"],
        [
            ["FR-1", "Load and validate the committed dataset", "Schema, identifier types, target values and amount bounds are checked; invalid rows are rejected or repaired."],
            ["FR-2", "Clean and document the data", "Duplicate, timestamp, amount, age, population, coordinate and categorical issues are handled and counted."],
            ["FR-3", "Engineer prior-only features", "Each historical feature uses only rows that precede the current transaction for the same customer."],
            ["FR-4", "Train and compare three classifiers", "Logistic Regression, Decision Tree and Random Forest are fitted with class weighting."],
            ["FR-5", "Select a model without touching the test set", "Five-fold stratified CV on the training split produces the selection metrics."],
            ["FR-6", "Evaluate on a held-out test set", "Accuracy, precision, recall, F1, ROC-AUC, PR-AUC and a confusion matrix are written to reports."],
            ["FR-7", "Score an existing customer", "The UI accepts a sampled customer and transaction details and returns model, behaviour, anomaly and risk outputs."],
            ["FR-8", "Score a new customer", "The UI accepts a customer with no history and reweights the risk score without inventing a baseline."],
            ["FR-9", "Explain a prediction", "The result page shows the strongest local feature contributions and their direction."],
            ["FR-10", "Persist and review predictions", "Every saved score is written to SQLite and can be filtered, opened and deleted."],
            ["FR-11", "Expose a JSON API", "Health and prediction endpoints validate input and return structured errors."],
            ["FR-12", "Show model and behaviour insights", "Dedicated pages present metrics, curves, importance, profiles and indicator frequencies."],
        ],
        [0.55, 2.2, 3.45],
        font_size=8.5,
    )
    b.p("The non-functional requirements are equally important:")
    for item in [
        "Correctness: no target leakage, no test-set tuning and no future information in historical features.",
        "Reproducibility: fixed random seed (42), saved split metadata, pinned libraries and generated reports.",
        "Usability: a reviewer can score a transaction in one form, see the risk band and understand the main reasons without reading code.",
        "Performance: the model and profiles are loaded once at start-up; scoring a single transaction is fast on a CPU.",
        "Maintainability: configuration, feature engineering, training, evaluation, risk scoring, prediction and persistence are separate modules.",
        "Portability: the project runs on Windows, Linux and macOS with the same Python code.",
        "Ethics and safety: the dataset is synthetic, direct identifiers are removed, the UI states that the system is not a production decision tool, and the risk score is explicitly labelled a heuristic.",
    ]:
        b.bullet(item)

    b.p(
        "Technical feasibility is supported by the small data volume and CPU-friendly models. Economic "
        "feasibility is strong because every dependency is open source and no cloud service is required. "
        "Operational feasibility is supported by a one-command pipeline and a local Flask server. Legal "
        "and ethical feasibility depends on using the public synthetic sample, keeping direct identifiers "
        "out of the committed data, and not presenting the prototype as a real fraud decision system. The "
        "dataset licence is Apache-2.0 as declared by the public mirror, and the project documentation "
        "records the source URL. Schedule feasibility was managed by building the pipeline in stages: "
        "data validation, feature engineering, model training, evaluation, analytics, application, tests "
        "and report."
    )


def chapter_3(b) -> None:
    b.chapter(3, "DATASET DESCRIPTION AND PREPROCESSING")

    b.section("3.1", "Dataset Source and Description")
    b.p(
        "Justice Chain uses the public synthetic Sparkov credit-card fraud dataset distributed through a "
        "Hugging Face mirror. The upstream data is widely used for fraud-detection teaching and was "
        "generated by Sparkov; it contains synthetic customers, merchants, locations and transactions, "
        "not real bank records. The mirror declares the Apache-2.0 licence. The source URL and licence "
        "are recorded in data/raw/source_metadata.json and repeated in the dashboard."
    )
    b.p(
        "The full public file contains 1,048,575 transactions for 943 customers, including 6,006 frauds "
        "(0.573%). Loading and committing the full file would make the repository unnecessarily large and "
        "would slow every experiment. The project therefore commits a reproducible customer-level sample "
        "of 100 customers. The sample contains 126,337 transactions and 545 frauds (0.431%), covering "
        "2019-01-01 00:14 to 2020-03-10 16:07. All transactions for each selected customer are retained, "
        "so the timeline needed for historical features remains complete."
    )
    b.table(
        "Public source and committed project sample.",
        ["Dataset", "Transactions", "Customers", "Frauds", "Fraud rate"],
        [
            ["Public Sparkov mirror (full)", "1,048,575", "943", "6,006", "0.573%"],
            ["Committed Justice Chain sample", "126,337", "100", "545", "0.431%"],
        ],
        [2.35, 1.2, 1.0, 0.8, 0.85],
        font_size=9,
    )
    b.p(
        "The sampling procedure selects customers, not individual rows, with a fixed random seed of 42. "
        "A row-level sample would break each customer's history and make prior-only features impossible "
        "to compute correctly. The sample is therefore a set of complete customer timelines, and the "
        "random seed makes the selection reproducible."
    )

    b.section("3.2", "Dataset Schema and Target Variable")
    b.p(
        "The committed CSV has 17 columns. Table 3.2 describes each field. The target is is_fraud, a "
        "binary label where 1 means fraud and 0 means legitimate. Transaction and customer identifiers "
        "are stored as strings so that long numeric identifiers are not converted to floating point and "
        "silently rounded."
    )
    b.table(
        "Columns in the committed dataset.",
        ["Column", "Type", "Description"],
        [
            ["transaction_id", "string", "Source transaction number (trans_num); unique per transaction."],
            ["customer_id", "string", "Opaque card identifier used as the customer key."],
            ["timestamp", "datetime", "Date and time of the transaction."],
            ["amount", "float", "Transaction amount in US dollars."],
            ["merchant", "string", "Merchant name; the source fraud_ prefix is removed."],
            ["merchant_category", "category", "One of 14 merchant categories (for example shopping_net, grocery_pos)."],
            ["city", "string", "Customer city."],
            ["state", "string", "Two-letter US state code."],
            ["customer_lat / customer_long", "float", "Customer latitude and longitude."],
            ["merchant_lat / merchant_long", "float", "Merchant latitude and longitude."],
            ["city_population", "integer", "Population of the customer's city."],
            ["customer_age", "float", "Age at transaction time, derived from date of birth and clipped to 18-100."],
            ["gender", "category", "F, M or Unknown after cleaning."],
            ["is_fraud", "integer", "Target: 1 = fraud, 0 = legitimate."],
            ["data_origin", "string", "Provenance marker (sparkov_public_sample_v1)."],
        ],
        [1.65, 0.9, 3.65],
        font_size=8.5,
    )
    b.p(
        "Direct identifiers from the original file were dropped: first name, last name, street, zip code, "
        "job, date of birth, unix time and the CSV index. Customer age is retained as a derived, clipped "
        "value because it is useful for the model and is not a direct identifier on its own. The public "
        "dataset has no device, IP address, channel or payment-method columns, so the project does not "
        "invent them."
    )

    b.section("3.3", "Data Cleaning and Preprocessing")
    b.p(
        "Cleaning is implemented in scripts/data_cleaning.py and produces an auditable report. The "
        "committed sample already has no missing values, but the cleaning rules are still exercised by "
        "tests that inject dirty rows, so the pipeline is not relying on a lucky input file. The main "
        "operations are:"
    )
    for item in [
        "Convert customer_id and transaction_id to strings before any numeric operation.",
        "Parse timestamps, remove exact duplicate rows and remove duplicate transaction identifiers.",
        "Drop rows with invalid timestamps, non-numeric amounts, amounts outside (0, 1,000,000] or target values other than 0 and 1.",
        "Clip customer_age to 18-100, replace invalid ages with missing values and impute the median.",
        "Validate city_population, replace negative values and impute the median.",
        "Validate latitude and longitude ranges; invalid coordinates become missing values and are handled by the model imputer.",
        "Normalise merchant names, remove the source fraud_ prefix, upper-case state codes and standardise gender to F, M or Unknown.",
        "Canonicalise merchant_category and state to the values understood by the encoder; unseen values fall back to Other or Unknown.",
        "Record every repaired, dropped or replaced value in the cleaning report so that the transformation is transparent.",
    ]:
        b.bullet(item)
    b.p(
        "The model pipeline repeats imputation and scaling inside each cross-validation fold. This is "
        "important: fitting a scaler or an imputer on the full training set before cross-validation can "
        "leak information across folds. The saved pipeline contains the fitted preprocessor, so the "
        "dashboard uses exactly the same transformation as the offline evaluation."
    )

    b.section("3.4", "Feature Engineering")
    b.p(
        "The raw columns describe a single transaction, but fraud is often visible in how a transaction "
        "differs from the customer's earlier behaviour. The project therefore builds 31 features: 28 "
        "numeric and 3 categorical. Historical features are computed per customer in timestamp order, and "
        "the current row is never included in its own history. The implementation uses expanding windows "
        "and a deque for the 24-hour velocity, which keeps the computation causal."
    )
    b.p(
        "The feature set covers seven ideas. Amount features describe the raw and log amount and its "
        "deviation from the customer's prior mean and standard deviation. Time features describe the hour, "
        "day of week, weekend and night flags, and the circular distance from the customer's usual hour. "
        "Location features describe the haversine distance from the customer's home coordinates to the "
        "merchant, the prior average distance and the current-to-prior distance ratio. Familiarity "
        "features describe how often the customer has used the same merchant, city and category. Velocity "
        "features describe how many transactions occurred in the previous 24 hours and how long it has "
        "been since the previous transaction. Flag features mark a new merchant, city or state, an unusual "
        "hour and whether any history exists. The three categorical features are merchant category, gender "
        "and state."
    )
    feature_rows = [
        ["Amount", "amount", "Raw transaction amount."],
        ["Amount", "amount_log", "log1p(amount), which reduces the influence of very large amounts."],
        ["Amount", "amount_deviation_ratio", "Current amount divided by (prior mean amount + 1)."],
        ["Amount", "amount_zscore", "Standardised deviation from the prior amount distribution."],
        ["Amount", "amount_deviation_pct", "Percentage deviation from the prior mean amount."],
        ["Time", "txn_hour", "Hour of day (0-23)."],
        ["Time", "txn_day_of_week", "Day of week (0 = Monday)."],
        ["Time", "is_weekend", "1 if the transaction is on Saturday or Sunday."],
        ["Time", "is_night", "1 if the hour is 22-23 or 0-3."],
        ["Time", "hour_deviation", "Circular distance from the current hour to the prior mean hour."],
        ["Time", "is_unusual_hour", "1 if the circular deviation exceeds twice the prior hour standard deviation."],
        ["Location", "distance_from_home_km", "Haversine distance between customer and merchant coordinates."],
        ["Location", "prior_avg_distance_km", "Mean distance of the customer's earlier transactions."],
        ["Location", "distance_deviation_ratio", "Current distance divided by (prior mean distance + 1)."],
        ["History", "prior_txn_count", "Number of earlier transactions for the customer."],
        ["History", "prior_avg_amount", "Mean amount of earlier transactions."],
        ["History", "prior_std_amount", "Standard deviation of earlier amounts."],
        ["History", "has_history", "1 if at least one earlier transaction exists."],
        ["Familiarity", "merchant_familiarity", "Share of earlier transactions at the same merchant."],
        ["Familiarity", "city_familiarity", "Share of earlier transactions in the same city."],
        ["Familiarity", "category_familiarity", "Share of earlier transactions in the same merchant category."],
        ["Familiarity", "is_new_merchant", "1 if the merchant has not appeared in the customer's history."],
        ["Familiarity", "is_new_city", "1 if the city has not appeared in the customer's history."],
        ["Familiarity", "is_new_state", "1 if the state has not appeared in the customer's history."],
        ["Velocity", "txn_velocity_24h", "Number of earlier transactions in the previous 24 hours."],
        ["Velocity", "hours_since_last_txn", "Hours since the customer's previous transaction."],
        ["Context", "customer_age", "Age at transaction time."],
        ["Context", "city_population", "Population of the customer's city."],
        ["Categorical", "merchant_category", "Merchant category (one-hot encoded)."],
        ["Categorical", "gender", "F, M or Unknown (one-hot encoded)."],
        ["Categorical", "state", "Two-letter state code (one-hot encoded)."],
    ]
    b.table(
        "The 31 engineered features used by the models.",
        ["Group", "Feature", "Description"],
        feature_rows,
        [0.9, 1.75, 3.55],
        font_size=7.5,
    )
    b.p(
        "The feature summary confirms that 126,237 rows have prior history and only 100 rows, one per "
        "customer, are first transactions. There are 49,296 new-merchant events, 2 new-city events, 224 "
        "unusual-hour events and 29,367 night transactions. These counts are descriptive; a new merchant "
        "or a night transaction is not itself evidence of fraud."
    )

    b.section("3.5", "Train-Test Split")
    b.p(
        "The cleaned, feature-engineered data is split into 80% training and 20% test rows with "
        "stratification on the fraud label and a fixed random seed of 42. Stratification preserves the "
        "fraud rate in both parts. The test split is written to disk and is not used for model selection, "
        "threshold selection or preprocessing fits. Table 3.4 summarises the split."
    )
    b.table(
        "Stratified train/test split.",
        ["Split", "Rows", "Frauds", "Fraud rate", "Customers"],
        [
            ["Training", "101,069", "436", "0.4314%", "100"],
            ["Test (held out)", "25,268", "109", "0.4314%", "100"],
        ],
        [1.35, 1.15, 0.9, 1.05, 1.1],
        font_size=9,
    )
    b.p(
        "Both splits contain all 100 customers because the split is stratified by fraud label rather than "
        "by customer. This is a random row-level split after feature engineering, not a future-period "
        "split. It measures how well the model interpolates within the same customer timelines, but it "
        "does not prove that the model would generalise to future months or new customers. Chapter 6 "
        "returns to this limitation."
    )

    b.section("3.6", "Exploratory Data Analysis and Visualisations")
    b.p(
        "Exploratory analysis was performed before modelling to understand the class distribution, the "
        "amount distribution, the time and category patterns, and the relationships between features. The "
        "figures in this section are generated by the pipeline and stored under outputs/eda/."
    )
    b.figure(
        EDA / "class_distribution.png",
        "Class distribution in the 126,337-row sample. Fraud is 545 rows (0.431%) against 125,792 legitimate rows.",
        5.6,
    )
    b.p(
        "Figure 3.1 makes the imbalance concrete. A trivial majority-class classifier would be correct on "
        "99.57% of rows while detecting no fraud at all. For this reason, later chapters report precision, "
        "recall, F1, ROC-AUC and PR-AUC, and the confusion matrix is shown explicitly."
    )
    b.figure(
        EDA / "amount_distribution.png",
        "Transaction amount distribution by class. Fraudulent amounts are concentrated at higher values.",
        6.0,
    )
    b.p(
        "The legitimate class has a mean amount of 67.47 USD and a median of 45.56 USD, while the fraud "
        "class has a mean of 535.55 USD and a median of 370.61 USD. The distributions overlap, so amount "
        "alone cannot separate the classes, but a large amount relative to a customer's own history is a "
        "useful signal."
    )
    b.figure(
        EDA / "fraud_patterns.png",
        "Fraud rate by transaction hour (left) and merchant category (right).",
        6.2,
    )
    b.p(
        "Fraud is strongly concentrated at night. The fraud rate is 1.90% at 22:00 and 2.06% at 23:00, "
        "compared with values below 0.25% through most of the working day. The category view shows the "
        "highest rates for shopping_net (1.37%), grocery_pos (1.21%) and misc_net (0.99%). These are "
        "aggregate patterns in a synthetic dataset, not causal rules."
    )
    b.figure(
        EDA / "monthly_trend.png",
        "Monthly transaction volume and fraud rate across the sample period.",
        6.0,
    )
    b.p(
        "Monthly volume varies considerably, and the fraud rate moves between roughly 0.1% and 1.1%. The "
        "spikes illustrate why a single global fraud rate is not enough: the model must use transaction "
        "context, and any monitoring system would need to track drift over time."
    )
    b.figure(
        EDA / "correlation_heatmap.png",
        "Correlation heatmap of the numerical features. Most correlations are modest; amount and its deviations form the strongest cluster.",
        6.2,
    )
    b.p(
        "The strongest positive correlations with the target are amount (0.179), amount_deviation_ratio "
        "(0.140), amount_deviation_pct (0.139), prior_avg_amount (0.137), amount_log (0.107) and is_night "
        "(0.094). Correlations are descriptive and can miss non-linear relationships, which is one reason "
        "the project compares a linear model with tree-based models."
    )

    b.section("3.7", "Key Observations from EDA")
    for item in [
        "Fraud prevalence is low enough that accuracy is not a useful primary metric.",
        "Fraudulent amounts are larger on average, but the distributions overlap heavily.",
        "Night-time transactions have a much higher fraud rate than daytime transactions.",
        "Merchant category is highly predictive in this synthetic dataset, but this may reflect the data generator rather than a universal fraud rule.",
        "Several features are strongly related to each other (amount, amount_log and the amount-deviation features), so feature importance must be interpreted carefully.",
        "The sample contains only 100 customers, which limits the precision of customer-level conclusions.",
    ]:
        b.bullet(item)


def chapter_4(b) -> None:
    b.chapter(4, "METHODOLOGY AND ALGORITHM IMPLEMENTATION")

    b.section("4.1", "Proposed Methodology and Workflow")
    b.p(
        "The methodology follows a staged, reproducible pipeline. Each stage writes a report or an "
        "artifact that the next stage consumes, so a failure can be traced to a specific step. Figure 4.1 "
        "shows the complete workflow from the public ZIP file to the Flask dashboard."
    )
    b.figure(
        ASSETS / "workflow.png",
        "End-to-end Justice Chain workflow. Offline stages produce auditable artifacts; the Flask dashboard loads those artifacts at start-up.",
        5.7,
    )
    b.p(
        "The offline stages are: load and validate the public sample; clean the data and write a cleaning "
        "report; engineer prior-only features; generate EDA figures; create a stratified split; train "
        "three classifiers and run five-fold cross-validation; choose the best model by training-set F1; "
        "evaluate every model on the untouched test set; fit the Isolation Forest and exploratory K-Means "
        "segments; build customer behavioural profiles from the training split; compute permutation "
        "importance and save the explanation background. The online stage loads the persisted model, "
        "preprocessor, anomaly calibration and profiles, and scores transactions through the same feature "
        "engineering code used offline."
    )
    b.p(
        "A key design decision is the separation of concerns. The predictor does not contain a separate "
        "\"demo\" feature path: it calls build_inference_features and the saved pipeline, so the score shown "
        "in the browser is produced by the same transformation that was evaluated in Chapter 6. The web "
        "layer is responsible for input validation, persistence and presentation, not for re-implementing "
        "the model."
    )

    b.section("4.2", "Problem Formulation")
    b.p(
        "Let x be the 31-dimensional feature vector for a transaction and y in {0, 1} its label. The "
        "supervised task is to estimate P(y = 1 | x), the probability of fraud, and to classify the "
        "transaction as fraud when the probability is at least the decision threshold of 0.50. The "
        "training set contains 101,069 rows and the test set contains 25,268 rows. The test set is used "
        "once, after model selection, to estimate generalisation performance."
    )
    b.p(
        "The evaluation is framed around the fraud class because it is the minority and the class with "
        "the highest cost of error. A false negative is a fraudulent transaction that is not flagged; a "
        "false positive is a legitimate transaction that is flagged for review. The project reports both "
        "types of error and does not optimise a single number without context."
    )

    b.section("4.3", "Logistic Regression")
    b.p(
        "Logistic Regression models the log-odds of fraud as a linear combination of the input features: "
        "log(p / (1 - p)) = w.x + b, where p = P(y = 1 | x). The model is fitted by minimising a "
        "regularised negative log-likelihood. It is included because it is fast, interpretable and a "
        "useful baseline for a linearly separable problem. The implementation uses liblinear, a maximum "
        "of 3,000 iterations and class_weight='balanced'."
    )
    b.p(
        "The linear form is a limitation when fraud depends on interactions or thresholds, such as "
        "\"amount is large and the hour is unusual and the merchant is new\". The Decision Tree and Random "
        "Forest are included to capture such non-linearities. Logistic Regression nevertheless provides a "
        "useful check: if a simple linear model already separates the classes well, a complex model may "
        "not be necessary."
    )

    b.section("4.4", "Decision Tree")
    b.p(
        "A Decision Tree recursively partitions the feature space by choosing splits that reduce impurity. "
        "The project uses the CART algorithm with Gini impurity, a maximum depth of 8, a minimum of 20 "
        "samples per leaf and class_weight='balanced'. The depth and leaf constraints are deliberate: an "
        "unrestricted tree would memorise the training rows and produce a very unstable model."
    )
    b.p(
        "Decision Trees are easy to explain and can represent non-linear rules, but a single tree is "
        "highly sensitive to small changes in the data. The Random Forest addresses this instability by "
        "averaging many trees."
    )

    b.section("4.5", "Random Forest")
    b.p(
        "Random Forest builds an ensemble of decision trees on bootstrap samples and random subsets of "
        "features, then averages their predicted probabilities. The ensemble reduces variance and usually "
        "improves generalisation over a single tree. The implementation uses 220 trees, a maximum depth of "
        "16, a minimum of 4 samples per leaf and class_weight='balanced_subsample'; the latter reweights "
        "each bootstrap sample so that the minority class is not ignored."
    )
    b.p(
        "The Random Forest is the most expensive model in the project (mean five-fold fit time 19.48 "
        "seconds), but it is still practical on a CPU. It also provides a natural basis for permutation "
        "importance and local occlusion explanations, which are used in the dashboard."
    )

    b.section("4.6", "Handling Class Imbalance")
    b.p(
        "The training set contains 436 frauds and 100,633 legitimate transactions. The project uses class "
        "weighting rather than SMOTE. With class_weight='balanced', the loss function gives the minority "
        "class a weight inversely proportional to its frequency; with balanced_subsample, the same idea is "
        "applied inside each bootstrap sample. This choice keeps the training data unchanged and makes the "
        "resampling decision transparent."
    )
    b.p(
        "Synthetic minority oversampling was avoided for two reasons. First, SMOTE would create synthetic "
        "fraud examples before the train/test split, which complicates the interpretation of the held-out "
        "result. Second, the project values a simple, auditable pipeline over a small potential gain that "
        "would be difficult to defend in a viva. The effect of class weighting is visible in the results: "
        "Logistic Regression achieves high recall but low precision, while the Random Forest achieves a "
        "better balance."
    )

    b.section("4.7", "Cross-Validation and Model Selection")
    b.p(
        "Model selection uses five-fold stratified cross-validation on the training split only. "
        "Stratification preserves the fraud rate in each fold. The pipeline, including imputation, scaling "
        "and one-hot encoding, is fitted inside each fold, so no information from the validation fold "
        "leaks into preprocessing. The scoring dictionary contains accuracy, precision, recall, F1, "
        "ROC-AUC and average precision (PR-AUC)."
    )
    b.p(
        "The selection rule is explicit: maximise mean cross-validated F1 for the fraud class; use mean "
        "recall as the first tie-breaker and mean ROC-AUC as the second. Accuracy is not used for "
        "selection because it is dominated by the majority class. The selected model is then fitted on the "
        "full training split and saved as fraud_pipeline.joblib. The test set is not touched during this "
        "process."
    )

    b.section("4.8", "Evaluation Metrics")
    b.p(
        "The held-out evaluation reports six metrics. Accuracy is the fraction of all rows that are "
        "classified correctly; it is included for completeness but is not the primary metric. Precision is "
        "TP / (TP + FP), the share of flagged transactions that are actually fraudulent. Recall is "
        "TP / (TP + FN), the share of fraudulent transactions that are flagged. F1 is the harmonic mean of "
        "precision and recall. ROC-AUC measures the probability that a random fraud receives a higher score "
        "than a random legitimate transaction. PR-AUC (average precision) summarises the precision-recall "
        "curve and is more informative when the positive class is rare."
    )
    b.p(
        "The confusion matrix is reported alongside the metrics so that the number of false positives and "
        "false negatives is visible. This matters for a review system: 40 false positives may be "
        "manageable for a team of analysts, while 27 missed frauds may be unacceptable, depending on the "
        "cost of each error. The project does not assume a single cost ratio; it reports the trade-off."
    )

    b.section("4.9", "Isolation Forest for Anomaly Detection")
    b.p(
        "The Isolation Forest is an unsupervised method that isolates observations by randomly selecting a "
        "feature and a split value. Anomalies require fewer splits to isolate and therefore receive a "
        "higher anomaly score. The project fits 220 trees with a contamination parameter of 0.01 on the "
        "training features after the saved preprocessor has transformed them. The raw score is converted "
        "to a percentile against the training distribution so that a reviewer sees a value between 0 and "
        "100."
    )
    b.p(
        "The anomaly detector is not trained on fraud labels and is not a classifier. It is used as a "
        "review signal: a transaction can be unusual without being fraudulent, and a fraud can look "
        "statistically ordinary. Chapter 6 reports the overlap with the fraud label as a descriptive "
        "statistic, not as a classification result."
    )

    b.section("4.10", "K-Means Customer Segmentation")
    b.p(
        "K-Means groups customers by aggregate behaviour: transaction count, average and standard "
        "deviation of amount, average hour, unique merchants and cities, night and weekend shares, average "
        "velocity and average distance. The ten features are standardised before clustering, and four "
        "clusters are fitted. The segments are exploratory: they describe groups of customers with similar "
        "activity, not groups that are proven fraudulent."
    )
    b.p(
        "The cluster labels are shown on the Behavioural Insights page with the number of customers and "
        "the average profile of each segment. Because the sample contains only 100 customers, some "
        "segments are very small (two or three customers), so the segment averages should not be treated "
        "as stable population estimates."
    )

    b.section("4.11", "Behavioural Deviation Scoring")
    b.p(
        "The behavioural layer compares a transaction with the customer's own training history. It builds "
        "a profile containing the number of transactions, mean and standard deviation of amount, average "
        "hour and hour spread, typical hour window, home city and state, average distance, merchant and "
        "category shares, and the p99 amount and distance. A transaction receives indicators when it "
        "deviates from this profile: an amount at least 2.5 times the average or with a z-score of at least "
        "3, an unusual hour, a new merchant, an unusual distance or a velocity spike."
    )
    b.p(
        "Indicators carry weights: amount 0.30, hour 0.15, location 0.20, distance 0.15, merchant 0.10, "
        "velocity 0.05 and category 0.05. The weighted indicators produce a 0-100 deviation score, and "
        "each indicator is returned with a human-readable explanation. The score is a review aid, not a "
        "fraud probability, and a customer with fewer than five historical transactions is treated as "
        "having no reliable baseline."
    )

    b.section("4.12", "Risk Scoring and Decision Bands")
    b.p(
        "The final risk score combines the supervised probability, the behavioural deviation score and the "
        "anomaly percentile. The weights are 65% model, 25% behaviour and 10% anomaly. The weighted value "
        "is mapped to four bands, shown in Table 4.1. The score is explicitly documented as a heuristic, "
        "not a calibrated probability."
    )
    b.table(
        "Risk bands and recommended actions.",
        ["Score range", "Band", "Recommended action", "Interpretation"],
        [
            ["0 to < 25", "Low", "Approve", "No strong signal; routine processing."],
            ["25 to < 50", "Moderate", "Monitor", "Some deviation; keep for review or monitoring."],
            ["50 to < 75", "High", "Manual review", "Multiple signals agree; analyst review recommended."],
            ["75 to 100", "Critical", "Block and review", "Strong combined evidence; immediate review."],
        ],
        [1.0, 1.0, 1.45, 2.75],
        font_size=9,
    )
    b.p(
        "Two transparent rules prevent a dangerous inconsistency. First, a customer with no behavioural "
        "history has the behavioural weight redistributed proportionally to the model and anomaly signals "
        "(86.7% model, 13.3% anomaly). Second, if the supervised probability is at or above the 0.50 "
        "decision threshold, the final score cannot fall below 60; if the probability is at or above 0.80, "
        "it cannot fall below 80. These escalation rules ensure that a model-flagged transaction is never "
        "labelled low risk merely because the other signals are quiet."
    )

    b.section("4.13", "System Architecture")
    b.p(
        "Figure 4.2 shows the architecture. The offline pipeline and the online serving layer share the "
        "same feature engineering and the same persisted preprocessor. The Flask application is stateless "
        "with respect to the model: it loads the artifacts once, validates each request, and writes saved "
        "predictions to SQLite. The browser receives rendered Jinja pages or JSON, depending on the route."
    )
    b.figure(
        ASSETS / "architecture.png",
        "Justice Chain system architecture: offline training pipeline, online serving layer, shared artifacts and local audit trail.",
        6.4,
    )
    b.p(
        "The separation has practical benefits. The offline pipeline can be rerun without restarting the "
        "web application, and the application can be tested with a fixture predictor. The SQLite database "
        "is intentionally local and disposable; it stores the submitted transaction, the model "
        "probability, the risk score and band, the behaviour and anomaly scores, and the full JSON "
        "payload for replay. It is not a production audit system, but it demonstrates the persistence and "
        "review workflow that a real deployment would need."
    )
