"""Build a compact project explanation and viva guide PDF.

This is a companion document to the full project report. It uses only the
committed project results and does not retrain or modify any artifact.
"""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch, mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

import matplotlib

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "report" / "assets"
OUTPUT = ROOT / "report" / "Justice_Chain_Project_Explanation.pdf"

NAVY = colors.HexColor("#0B1220")
INK = colors.HexColor("#162033")
MUTED = colors.HexColor("#5B6675")
TEAL = colors.HexColor("#0F9F8F")
TEAL_SOFT = colors.HexColor("#E6F7F4")
AMBER = colors.HexColor("#D98A17")
CORAL = colors.HexColor("#E5485D")
LIGHT = colors.HexColor("#F3F6F9")
GRID = colors.HexColor("#CBD5E1")
WHITE = colors.white

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DJV", str(FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DJV-B", str(FONT_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DJV-I", str(FONT_DIR / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFontFamily("DJV", normal="DJV", bold="DJV-B", italic="DJV-I")

PAGE_W, PAGE_H = A4
LEFT = RIGHT = 20 * mm
TOP = 20 * mm
BOTTOM = 18 * mm
CONTENT_W = PAGE_W - LEFT - RIGHT

STYLES = getSampleStyleSheet()
BODY = ParagraphStyle(
    "Body",
    parent=STYLES["BodyText"],
    fontName="DJV",
    fontSize=9.6,
    leading=14,
    textColor=INK,
    alignment=TA_JUSTIFY,
    spaceAfter=6,
)
BULLET = ParagraphStyle(
    "Bullet",
    parent=BODY,
    leftIndent=12,
    bulletIndent=3,
    spaceAfter=3,
    alignment=TA_LEFT,
)
H1 = ParagraphStyle(
    "H1",
    parent=STYLES["Heading1"],
    fontName="DJV-B",
    fontSize=16,
    leading=20,
    textColor=NAVY,
    spaceBefore=4,
    spaceAfter=8,
)
H2 = ParagraphStyle(
    "H2",
    parent=STYLES["Heading2"],
    fontName="DJV-B",
    fontSize=11.5,
    leading=15,
    textColor=TEAL,
    spaceBefore=10,
    spaceAfter=4,
)
CAPTION = ParagraphStyle(
    "Caption",
    parent=BODY,
    fontSize=8.2,
    leading=11,
    alignment=TA_CENTER,
    textColor=MUTED,
    spaceAfter=10,
)
SMALL = ParagraphStyle(
    "Small",
    parent=BODY,
    fontSize=8.2,
    leading=11,
    alignment=TA_LEFT,
    spaceAfter=2,
)
CELL = ParagraphStyle(
    "Cell",
    parent=BODY,
    fontSize=8.0,
    leading=10.6,
    alignment=TA_LEFT,
    spaceAfter=0,
)
CELL_B = ParagraphStyle("CellB", parent=CELL, fontName="DJV-B")
CELL_H = ParagraphStyle("CellH", parent=CELL, fontName="DJV-B", textColor=WHITE)


def P(text: str, style=BODY) -> Paragraph:
    return Paragraph(text, style)


def bullets(items: list[str]) -> list[Paragraph]:
    return [Paragraph(text, BULLET, bulletText="•") for text in items]


def table(
    headers: list[str],
    rows: list[list[str]],
    widths: list[float],
    font_size: float = 8.0,
    highlight_last: bool = False,
    padding: float = 3.0,
) -> Table:
    cell = ParagraphStyle(
        "CellDynamic",
        parent=CELL,
        fontSize=font_size,
        leading=font_size * 1.33,
    )
    cell_header = ParagraphStyle("CellHeaderDynamic", parent=cell, fontName="DJV-B", textColor=WHITE)

    data = [[Paragraph(h, cell_header) for h in headers]]
    for row in rows:
        data.append([Paragraph(str(value), cell) for value in row])

    style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.35, GRID),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), padding),
        ("BOTTOMPADDING", (0, 0), (-1, -1), padding),
    ]
    for index in range(1, len(data)):
        if index % 2 == 0:
            style.append(("BACKGROUND", (0, index), (-1, index), LIGHT))
    if highlight_last and len(data) > 2:
        style.append(("BACKGROUND", (0, -1), (-1, -1), TEAL_SOFT))

    result = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    result.setStyle(TableStyle(style))
    return result


def caption(text: str) -> Paragraph:
    return Paragraph(text, CAPTION)


def section(number: str, title: str) -> Paragraph:
    return Paragraph(f"{number}. {title}", H1)


def cover_page(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFillColor(NAVY)
    canvas.rect(0, 0, PAGE_W, PAGE_H, fill=1, stroke=0)

    canvas.setFillColor(TEAL)
    canvas.rect(0, PAGE_H - 8 * mm, PAGE_W, 3 * mm, fill=1, stroke=0)
    canvas.circle(PAGE_W - 28 * mm, PAGE_H - 42 * mm, 24 * mm, fill=0, stroke=0)

    canvas.setFillColor(WHITE)
    canvas.setFont("DJV-B", 11)
    canvas.drawString(LEFT, PAGE_H - 40 * mm, "CHITKARA UNIVERSITY  ·  CUIET, PUNJAB")

    canvas.setFont("DJV-B", 34)
    canvas.drawString(LEFT, PAGE_H - 82 * mm, "JUSTICE CHAIN")
    canvas.setFillColor(colors.HexColor("#9FE3D9"))
    canvas.setFont("DJV", 15)
    canvas.drawString(LEFT, PAGE_H - 95 * mm, "Credit-card fraud analytics with explainable risk scoring")

    canvas.setStrokeColor(TEAL)
    canvas.setLineWidth(2)
    canvas.line(LEFT, PAGE_H - 108 * mm, LEFT + 70 * mm, PAGE_H - 108 * mm)

    canvas.setFillColor(WHITE)
    canvas.setFont("DJV-B", 18)
    canvas.drawString(LEFT, PAGE_H - 124 * mm, "Project Explanation & Viva Guide")
    canvas.setFillColor(colors.HexColor("#C9D2DD"))
    canvas.setFont("DJV", 10.5)
    canvas.drawString(LEFT, PAGE_H - 134 * mm, "AIML (24CSE0316)  ·  B.E. CSE Batch 2024  ·  June–December 2026")

    canvas.setFillColor(colors.HexColor("#C9D2DD"))
    canvas.setFont("DJV", 9.5)
    canvas.drawString(LEFT, 82 * mm, "SUBMITTED BY")
    canvas.setFillColor(WHITE)
    canvas.setFont("DJV-B", 11)
    canvas.drawString(LEFT, 72 * mm, "Nakul  2410990467")
    canvas.drawString(LEFT, 64 * mm, "Manav  2410990435")
    canvas.drawString(LEFT, 56 * mm, "Manthan  2410990447")

    canvas.setFillColor(colors.HexColor("#C9D2DD"))
    canvas.setFont("DJV", 9.5)
    canvas.drawString(103 * mm, 82 * mm, "PROJECT GUIDE")
    canvas.setFillColor(WHITE)
    canvas.setFont("DJV-B", 10.5)
    canvas.drawString(103 * mm, 72 * mm, "Dr. Durgesh Srivastava")
    canvas.setFont("DJV", 9)
    canvas.drawString(103 * mm, 64 * mm, "Professor, Department of CSE")
    canvas.drawString(103 * mm, 57 * mm, "CUIET, Chitkara University, Punjab")

    canvas.setFillColor(colors.HexColor("#8B98A8"))
    canvas.setFont("DJV", 8)
    canvas.drawString(
        LEFT,
        28 * mm,
        "Academic prototype. Uses a public synthetic Sparkov sample, not real bank data. Not for production decisions.",
    )
    canvas.restoreState()


def body_page(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(GRID)
    canvas.setLineWidth(0.5)
    canvas.line(LEFT, PAGE_H - 14 * mm, PAGE_W - RIGHT, PAGE_H - 14 * mm)
    canvas.setFont("DJV", 7.8)
    canvas.setFillColor(MUTED)
    canvas.drawString(LEFT, PAGE_H - 12 * mm, "Justice Chain  ·  Project Explanation & Viva Guide")
    canvas.drawRightString(PAGE_W - RIGHT, PAGE_H - 12 * mm, "AIML (24CSE0316)")

    canvas.line(LEFT, 13 * mm, PAGE_W - RIGHT, 13 * mm)
    canvas.drawString(LEFT, 8.5 * mm, "Public synthetic Sparkov sample · Academic prototype")
    canvas.drawRightString(PAGE_W - RIGHT, 8.5 * mm, f"Page {doc.page - 1}")
    canvas.restoreState()


class GuideDoc(BaseDocTemplate):
    def __init__(self, filename: str, **kwargs):
        super().__init__(filename, **kwargs)
        cover_frame = Frame(LEFT, BOTTOM, CONTENT_W, PAGE_H - TOP - BOTTOM, id="cover")
        body_frame = Frame(LEFT, 16 * mm, CONTENT_W, PAGE_H - TOP - 20 * mm, id="body")
        self.addPageTemplates(
            [
                PageTemplate(id="cover", frames=[cover_frame], onPage=cover_page),
                PageTemplate(id="body", frames=[body_frame], onPage=body_page),
            ]
        )


def build() -> None:
    doc = GuideDoc(
        str(OUTPUT),
        pagesize=A4,
        leftMargin=LEFT,
        rightMargin=RIGHT,
        topMargin=TOP,
        bottomMargin=BOTTOM,
        title="Justice Chain - Project Explanation & Viva Guide",
        author="Nakul, Manav, Manthan",
        subject="AIML project explanation",
    )

    story: list = [NextPageTemplate("body"), PageBreak()]

    # Contents -------------------------------------------------------------
    story.append(Paragraph("Contents", H1))
    contents = [
        ("1", "Project at a Glance", "Problem, solution, scope and deliverables", "2"),
        ("2", "End-to-End Pipeline", "The ten stages from raw ZIP to dashboard", "3"),
        ("3", "Dataset and Provenance", "Sparkov source, sampling and 17 columns", "4"),
        ("4", "Cleaning and Feature Engineering", "Rules, 31 features and leakage prevention", "5"),
        ("5", "Models and Training", "LR, Decision Tree, Random Forest and 5-fold CV", "6"),
        ("6", "Results", "Cross-validation, held-out metrics, confusion matrix, thresholds", "7"),
        ("7", "Unsupervised and Behavioural Analytics", "Isolation Forest, K-Means, behaviour and risk", "8"),
        ("8", "Application, API and Database", "Flask pages, JSON API, SQLite and tests", "10"),
        ("9", "AIML Course Topic Mapping", "Where each standard course topic appears", "12"),
        ("10", "Viva Questions and Answers", "Fifteen likely questions with short answers", "13"),
        ("11", "Limitations, Ethics and Future Scope", "What the project does not claim", "15"),
        ("12", "One-Page Revision Sheet", "Every important number in one table", "16"),
    ]
    content_rows = [[number, title, note, page] for number, title, note, page in contents]
    story.append(table(["#", "Section", "What it covers", "Page"], content_rows, [0.3 * inch, 2.0 * inch, 3.75 * inch, 0.45 * inch]))
    story.append(Spacer(1, 8))
    story.append(
        P(
            "This guide explains the project in the same order in which it was built. "
            "The full evidence, code listings, screenshots and references are in the main report: "
            "<b>Justice_Chain_AIML_Project_Report.pdf</b>.",
            SMALL,
        )
    )

    # 1 -------------------------------------------------------------------
    story.append(PageBreak())
    story.append(section("1", "Project at a Glance"))
    story.append(
        P(
            "Justice Chain is an end-to-end credit-card fraud analytics prototype. Given one transaction and the "
            "customer's earlier transactions, it estimates the probability that the transaction is fraudulent, "
            "combines that probability with behavioural and anomaly evidence, produces a 0–100 risk score and a "
            "review band, explains the strongest local signals, and stores the result in an audit trail."
        )
    )
    story.append(Paragraph("The problem", H2))
    story.append(
        P(
            "Card fraud is rare, changes over time and is expensive to miss. A static rule such as “block every "
            "transaction above a fixed amount” is easy to explain but produces many false alarms and is easy to "
            "circumvent. A fraud analyst therefore needs a ranked, explainable signal: which transactions deserve "
            "attention first, why the model flagged them, and what evidence supports the recommendation."
        )
    )
    story.append(Paragraph("The solution", H2))
    story.append(
        P(
            "The project combines three complementary layers. A supervised Random Forest estimates fraud "
            "probability from prior-only transaction features. A rule-based behaviour score compares the "
            "transaction with the customer's own history. An Isolation Forest provides a label-free anomaly "
            "percentile as an additional review signal. The three signals are combined by a documented risk "
            "heuristic and presented in a Flask dashboard with a JSON API and a SQLite audit trail."
        )
    )
    story.append(Paragraph("What the project is and is not", H2))
    story.extend(
        bullets(
            [
                "<b>It is</b> a reproducible academic system: committed sample, fixed seed, saved artifacts, tests, "
                "dashboard and API.",
                "<b>It is not</b> a production fraud engine. The data is a public synthetic Sparkov sample, not real "
                "bank records, and the reported metrics are academic evidence rather than deployment proof.",
                "<b>The anomaly and segmentation layers are not fraud classifiers.</b> They are review and "
                "exploration signals. Only the supervised model outputs a fraud probability.",
            ]
        )
    )
    story.append(Paragraph("Deliverables", H2))
    story.append(
        P(
            "The repository contains the offline pipeline, saved model and preprocessor, evaluation reports, "
            "figures, customer profiles, the Flask application, the SQLite history layer, 45 automated tests and "
            "the full project report. The main entry points are <b>scripts/run_pipeline.py</b> for the offline "
            "build and <b>app.py</b> for the dashboard."
        )
    )

    # 2 -------------------------------------------------------------------
    story.append(PageBreak())
    story.append(section("2", "End-to-End Pipeline"))
    story.append(
        P(
            "Every stage writes a report or artifact that the next stage consumes. This makes a failure traceable "
            "to one step and lets the dashboard load exactly the artifacts that were evaluated. The ten stages are "
            "summarised below and shown in Figure 1."
        )
    )
    pipeline_rows = [
        ["1", "Public Sparkov ZIP", "Download and verify the public source", "Raw CSV + provenance JSON"],
        ["2", "Customer-level sample", "Select 100 complete customer timelines, seed 42", "126,337-row committed sample"],
        ["3", "Schema and cleaning", "Types, duplicates, timestamps, amounts, ages, categories", "Cleaned CSV + cleaning report"],
        ["4", "Feature engineering", "Expanding prior-only history, 31 features", "Feature CSV"],
        ["5", "Stratified split", "80/20 split on the fraud label", "101,069 train / 25,268 test rows"],
        ["6", "Five-fold CV", "Train and compare three classifiers", "CV results and selection"],
        ["7", "Held-out evaluation", "Freeze the test set and compute metrics", "Metrics, curves, confusion matrices"],
        ["8", "Anomaly, behaviour, segments", "Isolation Forest, customer baselines, K-Means", "Anomaly, behaviour and segmentation reports"],
        ["9", "Persist artifacts", "Save pipelines, profiles, metrics and figures", "models/ and outputs/"],
        ["10", "Flask dashboard", "Load artifacts and serve pages + API", "Dashboard, JSON API, SQLite history"],
    ]
    story.append(table(["#", "Stage", "What happens", "Output"], pipeline_rows, [0.3 * inch, 1.35 * inch, 2.65 * inch, 2.3 * inch]))
    workflow = ASSETS / "workflow.png"
    if workflow.exists():
        image = Image(str(workflow), width=4.15 * inch, height=4.15 * inch * 2486 / 2178)
        story.append(Spacer(1, 8))
        story.append(image)
        story.append(caption("Figure 1. The ten-stage Justice Chain pipeline. Offline stages produce auditable artifacts; the dashboard only reads them."))

    # 3 -------------------------------------------------------------------
    story.append(PageBreak())
    story.append(section("3", "Dataset and Provenance"))
    story.append(
        P(
            "Justice Chain uses the public <b>Sparkov synthetic credit-card fraud dataset</b>, distributed through a "
            "Hugging Face mirror and declared under the Apache-2.0 licence. The records are synthetic: the "
            "customers, merchants, locations and transactions were generated, and no real bank account or person is "
            "represented. The repository records the source URL, licence and checksum in "
            "<b>data/raw/source_metadata.json</b>."
        )
    )
    story.append(
        table(
            ["Dataset", "Transactions", "Customers", "Frauds", "Fraud rate"],
            [
                ["Public Sparkov mirror (full)", "1,048,575", "943", "6,006", "0.573%"],
                ["Committed Justice Chain sample", "126,337", "100", "545", "0.431%"],
            ],
            [2.3 * inch, 1.15 * inch, 0.9 * inch, 0.8 * inch, 0.9 * inch],
            highlight_last=True,
        )
    )
    story.append(caption("Table 1. The public source and the committed customer-level sample."))
    story.append(Paragraph("Why customer-level sampling?", H2))
    story.append(
        P(
            "The project samples <b>customers</b>, not individual rows. A row-level sample would break each "
            "customer's timeline, making “previous average amount” or “transactions in the last 24 hours” impossible "
            "to compute correctly. Selecting 100 complete customer histories preserves the order needed for "
            "prior-only features and makes the sample reproducible with seed 42. The sample covers "
            "2019-01-01 00:14 to 2020-03-10 16:07."
        )
    )
    story.append(Paragraph("The 17 committed columns", H2))
    columns = [
        ["transaction_id", "string", "Unique transaction key"],
        ["customer_id", "string", "Opaque customer key"],
        ["timestamp", "datetime", "Date and time of the transaction"],
        ["amount", "float", "Transaction amount in US dollars"],
        ["merchant", "string", "Merchant name with the source fraud_ prefix removed"],
        ["merchant_category", "category", "One of 14 merchant categories"],
        ["city", "string", "Customer home city"],
        ["state", "string", "Two-letter state code"],
        ["customer_lat / customer_long", "float", "Customer home coordinates"],
        ["merchant_lat / merchant_long", "float", "Merchant coordinates"],
        ["city_population", "integer", "Population of the customer's city"],
        ["customer_age", "integer", "Age at transaction time"],
        ["gender", "category", "F, M or Unknown"],
        ["is_fraud", "integer", "Target: 1 fraud, 0 legitimate"],
        ["data_origin", "string", "Provenance tag for the sample"],
    ]
    story.append(table(["Column", "Type", "Description"], columns, [1.8 * inch, 0.85 * inch, 3.9 * inch]))
    story.append(caption("Table 2. Columns in data/processed/transactions_cleaned.csv."))

    # 4 -------------------------------------------------------------------
    story.append(PageBreak())
    story.append(section("4", "Cleaning and Feature Engineering"))
    story.append(Paragraph("Cleaning rules", H2))
    story.extend(
        bullets(
            [
                "Transaction and customer identifiers are read as strings so long numbers are not rounded.",
                "The timestamp is parsed once and sorted inside each customer history.",
                "Duplicate transaction IDs are removed; amounts must be positive; the target must be 0 or 1.",
                "Age is restricted to a plausible 18–100 range; missing ages are repaired from the date of birth where possible.",
                "Categories and states are normalised; unexpected values are mapped to a safe Unknown category.",
                "Direct identifiers such as name, street, ZIP, job and date of birth are dropped before the sample is committed.",
            ]
        )
    )
    story.append(Paragraph("Prior-only feature engineering", H2))
    story.append(
        P(
            "The central rule is <b>prior-only</b>: for a transaction at row t, every historical feature may use only "
            "rows of the same customer that occurred earlier. The current row and all future rows are excluded. "
            "This is what makes the feature set usable for a real-time scorer. Examples:"
        )
    )
    story.extend(
        bullets(
            [
                "<b>prior_avg_amount</b> = mean amount of the customer's earlier transactions.",
                "<b>amount_zscore</b> = (current amount − prior mean) / prior standard deviation.",
                "<b>txn_velocity_24h</b> = number of earlier transactions in the previous 24 hours.",
                "<b>hours_since_last_txn</b> = hours between the current and the previous transaction.",
                "<b>merchant_familiarity</b> = whether this merchant appeared in the customer's earlier history.",
                "<b>distance_from_home_km</b> = haversine distance from the customer's home coordinates to the merchant.",
            ]
        )
    )
    feature_groups = [
        ["Transaction", "amount, amount_log, txn_hour, txn_day_of_week, is_weekend, is_night, customer_age, city_population, gender, state, merchant_category"],
        ["History", "prior_txn_count, prior_avg_amount, prior_std_amount, amount_zscore, amount_deviation_pct, amount_deviation_ratio, hours_since_last_txn, txn_velocity_24h, has_history"],
        ["Familiarity", "is_new_merchant, merchant_familiarity, category_familiarity, is_new_city, city_familiarity, is_new_state"],
        ["Location", "distance_from_home_km, prior_avg_distance_km, distance_deviation_ratio"],
        ["Time behaviour", "hour_deviation, is_unusual_hour"],
    ]
    story.append(table(["Group", "Features"], feature_groups, [1.05 * inch, 5.55 * inch]))
    story.append(caption("Table 3. The 31 features, grouped by meaning. 28 are numeric and 3 are categorical (merchant_category, gender, state)."))
    story.append(Paragraph("Leakage prevention", H2))
    story.append(
        P(
            "The target is never used to build a feature; there is no target encoding. The preprocessor (median "
            "imputation, scaling and one-hot encoding) is part of each scikit-learn Pipeline, so it is fitted inside "
            "each cross-validation fold on training rows only. The test split is frozen before model selection and "
            "is never used to choose a model, a threshold or a preprocessing step. The random split is stratified "
            "by fraud label; it measures interpolation within the same customer timelines, not future-month "
            "generalisation."
        )
    )

    # 5 -------------------------------------------------------------------
    story.append(PageBreak())
    story.append(section("5", "Models and Training"))
    story.append(
        P(
            "All three classifiers use the same 31-feature input and the same preprocessing pipeline. The comparison "
            "is therefore about the classifier, not about different data. Class imbalance is handled with class "
            "weights rather than synthetic oversampling, so no artificial fraud rows are created."
        )
    )
    model_rows = [
        ["Logistic Regression", "Linear baseline; liblinear, max_iter 3000", "balanced", "0.0934"],
        ["Decision Tree", "depth 8, min_samples_leaf 20", "balanced", "0.1964"],
        ["Random Forest", "220 trees, depth 16, leaf 4", "balanced_subsample", "0.6940"],
    ]
    story.append(table(["Model", "Configuration", "Class weight", "CV F1"], model_rows, [1.35 * inch, 2.55 * inch, 1.55 * inch, 0.7 * inch], highlight_last=True))
    story.append(caption("Table 4. The three candidate classifiers and their five-fold mean F1 on the training split. The highlighted Random Forest is the selected model."))
    story.append(Paragraph("Five-fold cross-validation", H2))
    story.append(
        P(
            "The training split is divided into five stratified folds. Each pipeline is fitted on four folds and "
            "scored on the fifth; the reported value is the mean over folds. The test split is untouched during this "
            "step. The selection rule is fixed in advance: highest mean F1 for the fraud class, with recall as the "
            "first tie-breaker and ROC-AUC as the second. The Random Forest wins clearly, so it is persisted as "
            "<b>models/fraud_pipeline.joblib</b> and used by the dashboard."
        )
    )
    story.append(Paragraph("Why these three models?", H2))
    story.extend(
        bullets(
            [
                "<b>Logistic Regression</b> is the interpretable linear baseline. It shows how far a simple weighted sum of features can go.",
                "<b>Decision Tree</b> captures non-linear splits and is easy to visualise, but a single tree is unstable and over-confident.",
                "<b>Random Forest</b> averages many decorrelated trees, reducing variance while keeping non-linear interactions. It gives the best precision–recall balance here.",
            ]
        )
    )

    # 6 -------------------------------------------------------------------
    story.append(PageBreak())
    story.append(section("6", "Results"))
    story.append(Paragraph("Cross-validation on the training split", H2))
    cv_rows = [
        ["Logistic Regression", "0.0934 ± 0.0034", "0.0492", "0.9036", "0.9705", "0.2478", "5.00"],
        ["Decision Tree", "0.1964 ± 0.0166", "0.1107", "0.8785", "0.9326", "0.4487", "2.45"],
        ["Random Forest", "0.6940 ± 0.0503", "0.7043", "0.6858", "0.9903", "0.7646", "19.48"],
    ]
    story.append(table(["Model", "F1", "Precision", "Recall", "ROC-AUC", "PR-AUC", "Fit (s)"], cv_rows, [1.35 * inch, 1.15 * inch, 0.8 * inch, 0.75 * inch, 0.75 * inch, 0.7 * inch, 0.6 * inch], highlight_last=True))
    story.append(caption("Table 5. Five-fold cross-validation means on the 101,069 training rows (436 frauds)."))
    story.append(Paragraph("Held-out test results at the 0.50 threshold", H2))
    test_rows = [
        ["Logistic Regression", "92.41%", "4.98%", "91.74%", "9.45%", "97.93%", "32.34%"],
        ["Decision Tree", "96.66%", "10.36%", "88.07%", "18.53%", "93.56%", "41.66%"],
        ["Random Forest", "99.73%", "67.21%", "75.23%", "71.00%", "99.10%", "82.30%"],
    ]
    story.append(table(["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"], test_rows, [1.4 * inch, 0.8 * inch, 0.8 * inch, 0.75 * inch, 0.65 * inch, 0.8 * inch, 0.7 * inch], highlight_last=True))
    story.append(caption("Table 6. Held-out metrics on 25,268 transactions (109 frauds, 0.431%)."))
    story.append(Paragraph("Random Forest confusion matrix", H2))
    cm_rows = [
        ["Predicted legitimate", "25,119 (TN)", "40 (FP)"],
        ["Predicted fraud", "27 (FN)", "82 (TP)"],
    ]
    story.append(table(["", "Actual legitimate", "Actual fraud"], cm_rows, [1.7 * inch, 2.45 * inch, 2.45 * inch]))
    story.append(caption("Table 7. Random Forest confusion matrix at threshold 0.50."))
    story.append(Paragraph("How to read the result", H2))
    story.extend(
        bullets(
            [
                "Accuracy alone is misleading: predicting “legitimate” for every row already gives 99.57% accuracy on this test set.",
                "The Random Forest catches 82 of 109 frauds (75.23% recall) while raising only 40 false positives (67.21% precision). About two out of three alerts are real fraud.",
                "Logistic Regression catches more frauds (100/109) but raises 1,908 false positives; its precision is only 4.98%. That is unusable for a small analyst team.",
                "The Decision Tree sits in between, with 96 true positives but 831 false positives.",
                "ROC-AUC measures ranking across all thresholds; PR-AUC focuses on the rare fraud class and is the more informative summary here.",
            ]
        )
    )
    story.append(Paragraph("Threshold sensitivity", H2))
    threshold_rows = [
        ["0.30", "97", "177", "12", "35.40%", "88.99%", "50.65%"],
        ["0.40", "93", "79", "16", "54.07%", "85.32%", "66.19%"],
        ["0.50 (default)", "82", "40", "27", "67.21%", "75.23%", "71.00%"],
        ["0.60", "74", "9", "35", "89.16%", "67.89%", "77.08%"],
        ["0.70", "69", "2", "40", "97.18%", "63.30%", "76.67%"],
        ["0.80", "49", "1", "60", "98.00%", "44.95%", "61.64%"],
    ]
    story.append(table(["Threshold", "TP", "FP", "FN", "Precision", "Recall", "F1"], threshold_rows, [0.95 * inch, 0.5 * inch, 0.5 * inch, 0.5 * inch, 0.9 * inch, 0.8 * inch, 0.8 * inch], font_size=7.6, padding=2.2))
    story.append(caption("Table 8. Threshold re-analysis with the saved Random Forest pipeline, without retraining."))
    story.append(
        P(
            "The operating point is a business choice: 0.60 cuts false positives from 40 to 9 while still "
            "catching 74 frauds; 0.70 leaves only 2 but misses 40. The app keeps 0.50 to match the reported metrics."
        )
    )

    # 7 -------------------------------------------------------------------
    story.append(PageBreak())
    story.append(section("7", "Unsupervised and Behavioural Analytics"))
    story.append(Paragraph("Isolation Forest: an anomaly review signal", H2))
    story.append(
        P(
            "The Isolation Forest is fitted on the 101,069 training rows with 220 trees and contamination 0.01. It "
            "does not see the fraud label. On the held-out set it flags 293 of 25,268 transactions (1.16%). Of the "
            "109 frauds, 61 are flagged (55.96%); 232 of the 25,159 legitimate transactions are also flagged "
            "(0.92%). The mean anomaly percentile is 92.36 for fraud rows and 50.07 for legitimate rows; the "
            "descriptive overlap precision is 0.2082."
        )
    )
    story.append(
        P(
            "<b>Important:</b> this is not a classifier. Its descriptive overlap F1 is 0.3035, and it is used only as "
            "an additional 10% weight in the review score, never as a fraud label."
        )
    )
    story.append(Paragraph("K-Means customer segments", H2))
    story.append(
        P(
            "K-Means groups the 100 customers using ten customer-level aggregates such as transaction count, "
            "average amount, average hour, unique merchants, night share and average distance. Four segments are "
            "formed: 51, 44, 3 and 2 customers. The first two principal components explain 34.4% and 21.5% of the "
            "variance. The segments describe transaction behaviour only; they do not prove that a customer or a "
            "segment is fraudulent."
        )
    )
    story.append(Paragraph("Behavioural deviation score", H2))
    story.append(
        P(
            "A profile is built for each customer from the training split: prior amount mean and standard "
            "deviation, typical hours, home location, merchant set, 95th-percentile distance and velocity. For a new "
            "transaction the engine checks seven indicators, each scored 0–100 and weighted as follows:"
        )
    )
    behaviour_rows = [
        ["Amount deviation", "30%"],
        ["Location / city familiarity", "20%"],
        ["Time-of-day deviation", "15%"],
        ["Distance from home", "15%"],
        ["Merchant familiarity", "10%"],
        ["24-hour velocity", "5%"],
        ["Merchant-category familiarity", "5%"],
    ]
    story.append(table(["Indicator", "Weight"], behaviour_rows, [4.6 * inch, 1.0 * inch]))
    story.append(caption("Table 9. Behavioural indicator weights. The weighted score is scaled to 0–100."))
    story.append(
        P(
            "On the test set the mean behaviour score is <b>49.03</b>; on fraud rows it is <b>73.47</b>. The most "
            "frequent indicator is merchant unfamiliarity (23,763 rows, including 107 frauds), followed by hour "
            "deviation (4,029 rows, 60 frauds) and amount deviation (1,487 rows, 81 frauds)."
        )
    )
    story.append(PageBreak())
    story.append(Paragraph("Risk scoring and decision bands", H2))
    story.append(
        P(
            "The final score is a documented heuristic, not a calibrated probability. For a customer with history: "
            "<b>risk = 0.65 × model probability × 100 + 0.25 × behaviour score + 0.10 × anomaly percentile</b>. "
            "For a new customer the behaviour weight is removed and the model and anomaly weights are renormalised "
            "to 86.7% and 13.3%."
        )
    )
    bands = [
        ["Low", "below 25", "Approve"],
        ["Moderate", "25 to below 50", "Monitor"],
        ["High", "50 to below 75", "Manual review"],
        ["Critical", "75 to 100", "Block and review"],
    ]
    story.append(table(["Band", "Score", "Recommended action"], bands, [1.1 * inch, 1.8 * inch, 2.6 * inch]))
    story.append(caption("Table 10. Risk bands. If the model probability is at least 0.50 the minimum score is 60; at least 0.80 raises it to 80."))
    story.extend(
        bullets(
            [
                "The model probability is the only learned signal; it carries 65% of the score.",
                "Behaviour and anomaly are review signals. They can move a transaction up or down the queue, but they never create a fraud probability.",
                "The escalation floors stop a strong model signal from being diluted: p ≥ 0.50 forces at least 60 (High), and p ≥ 0.80 forces at least 80 (Critical).",
                "The score is not calibrated. A score of 68 does not mean a 68% chance of fraud; it is a relative triage rank.",
            ]
        )
    )
    story.append(Paragraph("Two worked examples", H2))
    story.append(
        P(
            "<b>Existing customer (screenshot 5.3):</b> model 53.8%, behaviour 92, anomaly 100. "
            "Score = 0.65×53.8 + 0.25×92 + 0.10×100 = 34.97 + 23.00 + 10.00 = 67.97 → 68 (High)."
        )
    )
    contribution_rows = [
        ["Model probability", "53.8%", "65%", "34.97"],
        ["Behaviour score", "92", "25%", "23.00"],
        ["Anomaly percentile", "100", "10%", "10.00"],
        ["Final score", "—", "100%", "67.97 → 68 High"],
    ]
    story.append(table(["Signal", "Raw value", "Weight", "Points"], contribution_rows, [1.65 * inch, 1.05 * inch, 0.85 * inch, 2.25 * inch], highlight_last=True))
    story.append(caption("Worked example. How the three signals add up for the existing-customer score."))
    story.append(
        P(
            "<b>New customer (API example):</b> model 28.117%, anomaly 83.3, no behaviour baseline. "
            "Score = 0.867×28.117 + 0.133×83.3 = 24.38 + 11.08 = 35.46 → 35.5 (Moderate)."
        )
    )

    # 8 -------------------------------------------------------------------
    story.append(PageBreak())
    story.append(section("8", "Application, API and Database"))
    story.append(
        P(
            "The Flask application loads the saved artifacts at start-up and never trains in the browser. Every "
            "score is computed server-side by the same pipeline that was evaluated, so the dashboard and the JSON "
            "API share one code path."
        )
    )
    routes = [
        ["/", "Overview", "Dataset KPIs, selected model, provenance"],
        ["/analyze", "Transaction Analysis", "Existing or new customer form; risk gauge and explanations"],
        ["/history", "History", "SQLite audit trail with band filters and record replay"],
        ["/history/<id>", "Record detail", "Full stored prediction and input snapshot"],
        ["/model-insights", "Model Insights", "CV and held-out metrics, curves, confusion matrices, importance"],
        ["/behavioural-insights", "Behavioural Insights", "Customer profiles, deviation scores, indicator frequencies"],
        ["/api/health", "Health", "Application and artifact status"],
        ["/api/predict", "Prediction API", "JSON scoring for one transaction"],
        ["/api/model-info", "Model info", "Selected model, threshold, metrics and feature list"],
    ]
    story.append(table(["Route", "Page", "Purpose"], routes, [1.5 * inch, 1.5 * inch, 3.6 * inch], font_size=7.8))
    story.append(caption("Table 11. Main Flask routes."))
    architecture = ASSETS / "architecture.png"
    if architecture.exists():
        story.append(Image(str(architecture), width=6.3 * inch, height=6.3 * inch * 1694 / 2706))
        story.append(caption("Figure 2. Offline training artifacts feed the online Flask serving layer and the local audit trail."))
    artifact_heading = Paragraph("Saved artifacts", H2)
    artifact_rows = [
        ["models/fraud_pipeline.joblib", "Selected Random Forest pipeline (preprocessor + classifier)"],
        ["models/preprocessor.joblib", "Fitted preprocessing pipeline"],
        ["models/customer_profiles.joblib", "Per-customer behavioural baselines"],
        ["outputs/reports/model_metrics.json", "Held-out metrics and confusion matrices"],
        ["outputs/reports/cv_results.json", "Five-fold cross-validation results"],
        ["outputs/reports/anomaly_summary.json", "Isolation Forest results"],
        ["outputs/reports/segmentation_summary.json", "K-Means segments"],
        ["outputs/reports/behavioural_summary.json", "Behavioural scores and indicator frequencies"],
        ["outputs/reports/feature_importance.json", "Permutation importance"],
        ["outputs/reports/pipeline_summary.json", "Dataset, split and pipeline metadata"],
    ]
    story.append(
        KeepTogether(
            [
                artifact_heading,
                table(["Artifact", "Contents"], artifact_rows, [2.9 * inch, 3.7 * inch], font_size=7.5, padding=2.4),
                caption("Table 12. Artifacts loaded or reported by the application."),
            ]
        )
    )
    story.append(Paragraph("Audit trail", H2))
    story.append(
        P(
            "Each score is written to a local SQLite table with a record ID, timestamp, customer, transaction "
            "fields, model probability, behaviour score, anomaly percentile, risk score, band, action and the "
            "explanation payload. The History page reads this table; deleting it does not affect the trained model. "
            "The database is local and disposable."
        )
    )
    story.append(Paragraph("How to run", H2))
    code_style = ParagraphStyle("Code", parent=SMALL, fontName="Courier", fontSize=8, leading=11, backColor=LIGHT, borderPadding=5)
    story.append(
        Paragraph(
            "python -m venv .venv<br/>"
            ".\\.venv\\Scripts\\Activate.ps1<br/>"
            "pip install -r requirements.txt<br/>"
            "python scripts/run_pipeline.py<br/>"
            "python app.py<br/>"
            "pytest -q",
            code_style,
        )
    )
    story.append(Spacer(1, 4))
    story.append(
        P(
            "The application runs at <b>http://127.0.0.1:5000</b>. The automated suite contains 45 tests and "
            "completed in 32.17 seconds on the development machine."
        )
    )

    # 9 -------------------------------------------------------------------
    story.append(PageBreak())
    story.append(section("9", "AIML Course Topic Mapping"))
    story.append(
        P(
            "The table maps the project to topics that appear in a standard Artificial Intelligence and Machine "
            "Learning course. The middle column is the project-specific answer to “where is this used?”, and the "
            "last column points to the chapter or section of the main report where the topic is discussed."
        )
    )
    syllabus_rows = [
        ["Introduction to AI and ML; types of learning", "Supervised, unsupervised and rule-based components in one system", "Chapter 1"],
        ["Data collection and dataset description", "Sparkov source, sampling, schema and provenance", "Chapter 3"],
        ["Data cleaning and preprocessing", "Types, duplicates, invalid values, missing values, scaling, encoding", "3.3, 5.3"],
        ["Exploratory data analysis", "Class imbalance, amount, time, category, correlation and monthly trends", "3.6, 3.7"],
        ["Feature engineering and representation", "31 prior-only features, familiarity, velocity and deviation", "3.4, 5.4"],
        ["Supervised classification", "Logistic Regression, Decision Tree and Random Forest", "4.3–4.5, 5.5"],
        ["Bias–variance and overfitting", "Depth limits, min_samples_leaf, ensemble averaging, CV", "4.4–4.7"],
        ["Class imbalance", "Class weights, precision–recall, threshold analysis", "4.6, 6.6"],
        ["Model selection and cross-validation", "Five-fold stratified CV, pre-declared selection rule", "4.7, 6.2"],
        ["Evaluation metrics", "Confusion matrix, accuracy, precision, recall, F1, ROC-AUC, PR-AUC", "4.8, 6.3–6.7"],
        ["Unsupervised learning: clustering", "K-Means customer segmentation and PCA projection", "4.10, 6.9"],
        ["Anomaly detection", "Isolation Forest as a label-free review signal", "4.9, 6.8"],
        ["Explainability", "Permutation importance and local occlusion sensitivity", "5.7, 6.7"],
        ["Deployment and system design", "Flask pages, JSON API, saved artifacts, SQLite audit trail", "Chapter 5, 8"],
        ["Ethics and responsible use", "Synthetic data, privacy, limitations and non-production disclaimer", "8.4, 7.3"],
    ]
    story.append(table(["Syllabus topic", "Where it appears in Justice Chain", "Report"], syllabus_rows, [2.2 * inch, 3.65 * inch, 0.8 * inch]))
    story.append(caption("Table 13. Standard AIML topic mapping with pointers to the main report."))
    story.append(Paragraph("How to use this table in the viva", H2))
    story.extend(
        bullets(
            [
                "Follow the project order: problem, data, cleaning, features, models, evaluation, deployment, limitations.",
                "For a definition question, give the definition first, then the exact Justice Chain example and number.",
                "If asked “where is this used?”, point to the middle column instead of giving a generic textbook answer.",
                "Keep the boundary clear: fraud probability is supervised; anomaly detection and segmentation are unsupervised review signals.",
                "Close with the limitation: synthetic sample, random split, heuristic risk score and no production claim.",
            ]
        )
    )

    # 10 ------------------------------------------------------------------
    story.append(PageBreak())
    story.append(section("10", "Viva Questions and Answers"))
    qa = [
        ("Why did you sample customers instead of rows?",
         "Because every historical feature depends on the customer's earlier transactions. A row-level sample would break the timeline and make prior averages, velocity and familiarity meaningless. Selecting 100 complete customer histories preserves order and keeps the sample reproducible with seed 42."),
        ("What is data leakage and how did you prevent it?",
         "Leakage is when information from the target or the future enters training. Here all history features use only earlier rows of the same customer; the target is never used as an input; the preprocessor is fitted inside each CV fold; and the test set is frozen before model selection, threshold selection and preprocessing."),
        ("Why is accuracy misleading on this dataset?",
         "Fraud is only 0.431% of the sample. A model that predicts legitimate for every row gets 99.57% accuracy while catching zero fraud. Precision, recall, F1 and PR-AUC are the meaningful metrics."),
        ("Why did Random Forest win over Logistic Regression?",
         "Logistic Regression has higher recall (91.74%) but only 4.98% precision, producing 1,908 false positives. Random Forest has 67.21% precision and 75.23% recall, giving the best F1 (71.00%) and PR-AUC (82.30%) with only 40 false positives."),
        ("What does precision 67.21% mean in practice?",
         "About two out of every three transactions the model flags are actually fraud. The remaining third are false alarms that an analyst would review and dismiss."),
        ("Why keep the threshold at 0.50?",
         "It is the configured default that matches the reported metrics and the dashboard. The threshold is exposed so a team can move it to 0.60 for higher precision or 0.40 for higher recall. The right choice depends on the relative cost of a missed fraud and a false alarm."),
        ("Why use class weights instead of SMOTE?",
         "Class weights change the loss without inventing transactions. The data is a synthetic sample with a real timeline; duplicating or interpolating fraud rows could create unrealistic histories and leak information across neighbours. Weights are simpler and reproducible."),
        ("What is the difference between ROC-AUC and PR-AUC?",
         "ROC-AUC measures ranking across all thresholds and can look high even when the positive class is rare. PR-AUC focuses on precision and recall for the fraud class, so it is more informative under extreme imbalance."),
        ("Why is Isolation Forest not called a classifier?",
         "It is trained without fraud labels and only measures how unusual a row is. It flags 1.16% of test rows and captures 61 of the 109 frauds (55.96%), but 232 of its 293 alerts are legitimate (precision 20.82%). That is useful as a review signal, but it is not a calibrated fraud probability and must not be reported as one."),
        ("What is the behavioural score?",
         "It compares a transaction with the customer's own training history: amount, hour, location, distance, merchant familiarity, velocity and category. Seven weighted indicators produce a 0–100 score. It is rule-based and interpretable; it is not a second machine-learning model."),
        ("How is the final risk score calculated?",
         "For an existing customer: 0.65 × model probability × 100 + 0.25 × behaviour + 0.10 × anomaly. For a new customer the behaviour weight is removed and the other two are renormalised to 86.7% and 13.3%. The result is clipped to 0–100 and mapped to a band."),
        ("What happens when a new customer is scored?",
         "There is no behavioural baseline, so the behaviour weight is removed. The model and anomaly weights are renormalised, age defaults to 35 and gender to Unknown. The UI states that this is a new-customer score rather than pretending a history exists."),
        ("What is stored in SQLite?",
         "Each prediction stores the input snapshot, model probability, behaviour score, anomaly percentile, risk score, band, recommended action and explanation payload. The History page reads this audit trail; the database is local and can be deleted without affecting the model."),
        ("What are the main limitations?",
         "The data is a public synthetic sample, the split is random rather than future-month, the dataset lacks device/IP/channel fields, the risk score is a documented heuristic, and the sample has only 100 customers. The results are academic evidence, not production proof."),
        ("What would you improve next?",
         "A time-based validation split, probability calibration, cost-sensitive threshold selection, drift monitoring, more customers and frauds, richer features, authentication and role-based access, and a proper review workflow with analyst feedback."),
    ]
    for index, (question, answer) in enumerate(qa, start=1):
        story.append(
            KeepTogether(
                [
                    Paragraph(f"Q{index}. {question}", ParagraphStyle("Q", parent=BODY, fontName="DJV-B", textColor=NAVY, spaceBefore=6, spaceAfter=2)),
                    P(answer),
                ]
            )
        )

    # 11 ------------------------------------------------------------------
    story.append(PageBreak())
    story.append(section("11", "Limitations, Ethics and Future Scope"))
    story.append(Paragraph("What the project does not claim", H2))
    story.extend(
        bullets(
            [
                "The data is synthetic and public; it is not real bank data and the results are not production evidence.",
                "The random 80/20 split measures interpolation within the same customer timelines, not performance on future months or entirely new customers.",
                "The risk score is a documented heuristic, not a calibrated probability. The anomaly and segmentation layers are not fraud classifiers.",
                "The sample contains 100 customers, so segment sizes and subgroup metrics are small and unstable.",
                "The project does not use device, IP, channel or payment-method fields because the public dataset does not contain them.",
            ]
        )
    )
    story.append(Paragraph("Ethics and responsible use", H2))
    story.append(
        P(
            "The source file's direct identifiers were dropped before the sample was committed, and the project "
            "does not attempt to re-identify anyone. The application runs locally and does not transmit transaction "
            "data to a third party. The model must not be used to deny a payment, label a person as a fraudster or "
            "make a credit, employment or legal decision. A real deployment would need representative data, "
            "calibration, fairness analysis, human oversight, security controls and compliance with financial and "
            "privacy regulation."
        )
    )
    story.append(Paragraph("Future scope", H2))
    story.extend(
        bullets(
            [
                "Time-based validation and a true future-month test set.",
                "Probability calibration and cost-sensitive threshold selection.",
                "Drift and performance monitoring for the deployed model.",
                "Richer features such as device, channel, merchant risk and graph relationships.",
                "Authentication, role-based access and an analyst feedback loop.",
                "Larger customer and fraud samples for stable subgroup evaluation.",
            ]
        )
    )

    # 12 ------------------------------------------------------------------
    story.append(PageBreak())
    story.append(section("12", "One-Page Revision Sheet"))
    revision_rows = [
        ["Dataset", "Public synthetic Sparkov credit-card fraud sample (Apache-2.0 mirror)"],
        ["Full source", "1,048,575 rows · 943 customers · 6,006 frauds (0.573%)"],
        ["Committed sample", "126,337 rows · 100 customers · 545 frauds (0.431%) · seed 42"],
        ["Date range", "2019-01-01 00:14 to 2020-03-10 16:07"],
        ["Split", "101,069 train (436 frauds) / 25,268 test (109 frauds)"],
        ["Features", "31 (28 numeric, 3 categorical: merchant_category, gender, state)"],
        ["Models", "Logistic Regression, Decision Tree, Random Forest"],
        ["Selection", "5-fold stratified CV; mean F1 primary, recall then ROC-AUC"],
        ["Random Forest CV", "F1 0.6940 ± 0.0503 · precision 0.7043 · recall 0.6858 · ROC 0.9903 · PR 0.7646"],
        ["Random Forest test", "accuracy 99.73% · precision 67.21% · recall 75.23% · F1 71.00% · ROC 99.10% · PR 82.30%"],
        ["Confusion matrix", "TN 25,119 · FP 40 · FN 27 · TP 82"],
        ["Threshold 0.60", "precision 89.16% · recall 67.89% · F1 77.08% · FP 9"],
        ["Anomaly", "293/25,268 flagged (1.16%); 61/109 frauds captured (55.96%); 232 legitimate alerts (precision 20.82%); mean percentile 92.36 vs 50.07"],
        ["Behaviour", "Mean score 49.03 overall; 73.47 on fraud rows; 7 weighted indicators"],
        ["Risk weights", "Model 65% · behaviour 25% · anomaly 10% (new customer 86.7/13.3)"],
        ["Risk bands", "Low <25 · Moderate 25–50 · High 50–75 · Critical 75–100"],
        ["Escalation", "Minimum 60 when p ≥ 0.50; minimum 80 when p ≥ 0.80"],
        ["Application", "Flask 3.1.3 · JSON API · SQLite audit trail · 5 dashboard pages"],
        ["Tests", "45 passed in 32.17 seconds"],
        ["Environment", "Python 3.12.5 · scikit-learn 1.6.1 · pandas 3.1.1 · numpy 2.5.5"],
    ]
    story.append(table(["Item", "Value"], revision_rows, [1.55 * inch, 5.05 * inch]))
    story.append(caption("Table 14. Every important number in one place."))
    story.append(Spacer(1, 8))
    story.append(
        P(
            "<b>One-sentence summary:</b> Justice Chain is a reproducible, explainable credit-card fraud analytics "
            "prototype that combines a supervised Random Forest, a rule-based behavioural score and a label-free "
            "anomaly signal into a documented 0–100 risk score, and serves it through a Flask dashboard with a JSON "
            "API and a SQLite audit trail.",
            SMALL,
        )
    )

    doc.build(story)
    print(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    build()
