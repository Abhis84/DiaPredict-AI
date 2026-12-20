"""Generate comprehensive, multi-page project documentation PDF for DiaPredict AI."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys
import textwrap
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from ml_engine import ALL_FEATURES, DiabetesMLEngine  # noqa: E402

OUT_PATH = BASE_DIR / "DiaPredict_AI_Project_Documentation.pdf"

# Color palette
DARK_NAVY = "#0f172a"
SLATE_900 = "#1e293b"
SLATE_700 = "#334155"
SLATE_500 = "#64748b"
BORDER = "#cbd5e1"
CARD_BG = "#f8fafc"
SOFT_BLUE = "#e0f2fe"
BLUE_ACCENT = "#0284c7"
CYAN = "#38bdf8"
GREEN = "#059669"
AMBER = "#d97706"
RED = "#e11d48"


class DocBuilder:
    """Helper for clean, overflow-safe A4 pagination in matplotlib PdfPages."""

    def __init__(self, pdf: PdfPages) -> None:
        self.pdf = pdf
        self.page_num = 0
        self.fig: Figure | None = None
        self.ax: Any = None
        self.y = 122.5
        self.cur_title = ""
        self.cur_subtitle = ""

    def start_page(self, title: str, subtitle: str) -> None:
        if self.fig is not None:
            self.finish_page()
        self.cur_title = title
        self.cur_subtitle = subtitle
        self.page_num += 1
        self.fig = Figure(figsize=(8.27, 11.69), dpi=150, facecolor="#ffffff")
        self.ax = self.fig.add_axes([0.0, 0.0, 1.0, 1.0])
        self.ax.set_xlim(0, 100)
        self.ax.set_ylim(0, 141.4)
        self.ax.axis("off")

        # Top header banner
        self.ax.add_patch(
            FancyBboxPatch((0, 127.2), 100, 14.2, boxstyle="square,pad=0", facecolor=DARK_NAVY, edgecolor="none")
        )
        self.ax.text(5.5, 136.8, "DIAPREDICT AI  —  COMPREHENSIVE TECHNICAL & CLINICAL DOCUMENTATION", color=CYAN, fontsize=8.3, fontweight="bold")
        self.ax.text(5.5, 131.8, title, color="#ffffff", fontsize=13.5, fontweight="bold")
        self.ax.text(5.5, 128.6, subtitle, color="#cbd5e1", fontsize=7.9)

        # Footer
        self.ax.plot([5.5, 94.5], [5.4, 5.4], color=BORDER, linewidth=0.7)
        self.ax.text(
            5.5,
            3.2,
            f"DiaPredict AI  •  Diabetes Risk Prediction & ML Analytics  •  Generated {datetime.now().strftime('%Y-%m-%d')}",
            fontsize=7.3,
            color=SLATE_500,
        )
        self.ax.text(94.5, 3.2, f"Page {self.page_num}", fontsize=7.5, fontweight="bold", color=SLATE_700, ha="right")
        self.y = 122.5

    def ensure_space(self, needed: float) -> None:
        if self.y - needed < 8.0:
            cont_title = self.cur_title if "(cont.)" in self.cur_title else f"{self.cur_title} (cont.)"
            self.start_page(cont_title, self.cur_subtitle)

    def finish_page(self) -> None:
        assert self.fig is not None
        if self.y < 6.8:
            raise RuntimeError(f"Page {self.page_num} overflowed bottom margin (y={self.y:.2f})")
        print(f"  Page {self.page_num:2d} ok (bottom y={self.y:5.1f}) | {self.cur_title}")
        self.pdf.savefig(self.fig)
        self.fig = None
        self.ax = None

    def heading(self, text: str, gap_before: float = 1.4) -> None:
        self.ensure_space(12.0 + gap_before)
        self.y -= gap_before
        self.ax.add_patch(
            FancyBboxPatch((5.5, self.y - 0.8), 1.3, 3.1, boxstyle="square,pad=0", facecolor=BLUE_ACCENT, edgecolor="none")
        )
        self.ax.text(8.0, self.y + 0.75, text, color=DARK_NAVY, fontsize=10.5, fontweight="bold", va="center")
        self.y -= 4.0

    def paragraph(self, text: str, width: int = 96, fontsize: float = 8.3, color: str = SLATE_900, line_h: float = 2.35, x: float = 5.8) -> None:
        lines = textwrap.wrap(text, width=width)
        self.ensure_space(len(lines) * line_h + 2.0)
        for ln in lines:
            self.ax.text(x, self.y, ln, fontsize=fontsize, color=color, va="top")
            self.y -= line_h
        self.y -= 1.1

    def bullet(self, title: str, body: str, width: int = 94, fontsize: float = 7.95, line_h: float = 2.08, x: float = 6.2) -> None:
        body_lines = textwrap.wrap(body, width=width)
        needed = (1 + len(body_lines)) * line_h + 1.2 if title else len(body_lines) * line_h + 1.2
        self.ensure_space(needed)
        self.ax.text(x, self.y, "•", fontsize=9.0, fontweight="bold", color=BLUE_ACCENT, va="top")
        if title:
            self.ax.text(x + 2.0, self.y, title, fontsize=fontsize, fontweight="bold", color=DARK_NAVY, va="top")
            self.y -= line_h
            for ln in body_lines:
                self.ax.text(x + 2.0, self.y, ln, fontsize=fontsize - 0.1, color=SLATE_700, va="top")
                self.y -= line_h - 0.05
        else:
            for ln in body_lines:
                self.ax.text(x + 2.0, self.y, ln, fontsize=fontsize, color=SLATE_700, va="top")
                self.y -= line_h
        self.y -= 0.75

    def card_box(
        self,
        title: str,
        lines: list[str],
        accent: str = BLUE_ACCENT,
        bg: str = CARD_BG,
        fontsize: float = 7.9,
        line_h: float = 2.22,
        wrap_w: int = 92,
    ) -> None:
        wrapped: list[str] = []
        for raw in lines:
            wrapped.extend(textwrap.wrap(raw, width=wrap_w) or [""])
        box_h = 4.5 + len(wrapped) * line_h + 1.1
        self.ensure_space(box_h + 2.5)
        top_y = self.y
        bot_y = top_y - box_h
        self.ax.add_patch(
            FancyBboxPatch(
                (5.5, bot_y),
                89.0,
                box_h,
                boxstyle="round,pad=0.25,rounding_size=1.0",
                facecolor=bg,
                edgecolor=BORDER,
                linewidth=0.75,
            )
        )
        self.ax.add_patch(
            FancyBboxPatch((5.5, bot_y), 1.0, box_h, boxstyle="square,pad=0", facecolor=accent, edgecolor="none")
        )
        self.ax.text(7.8, top_y - 1.5, title, fontsize=8.6, fontweight="bold", color=DARK_NAVY, va="top")
        cur_y = top_y - 4.3
        for ln in wrapped:
            self.ax.text(7.8, cur_y, ln, fontsize=fontsize, color=SLATE_700, va="top")
            cur_y -= line_h
        self.y = bot_y - 2.0

    def table(
        self,
        headers: list[str],
        rows: list[list[str]],
        col_xs: list[float],
        wrap_chars: list[int] | None = None,
        base_row_h: float = 3.0,
        line_h: float = 2.15,
        fontsize: float = 7.3,
    ) -> None:
        hdr_h = 3.2
        self.ax.add_patch(
            FancyBboxPatch((5.5, self.y - hdr_h), 89.0, hdr_h + 0.3, boxstyle="square,pad=0", facecolor="#e2e8f0", edgecolor="none")
        )
        for h_txt, cx in zip(headers, col_xs):
            self.ax.text(cx, self.y - hdr_h / 2 + 0.1, h_txt, fontsize=fontsize, fontweight="bold", color=DARK_NAVY, va="center")
        self.y -= hdr_h + 0.25

        for idx, row in enumerate(rows):
            wrapped_cells: list[list[str]] = []
            for c_idx, val in enumerate(row):
                if wrap_chars and c_idx < len(wrap_chars) and wrap_chars[c_idx] > 0:
                    wrapped_cells.append(textwrap.wrap(val, width=wrap_chars[c_idx]) or [""])
                else:
                    wrapped_cells.append([val])
            max_lines = max(len(c) for c in wrapped_cells)
            row_h = max(base_row_h, 1.3 + max_lines * line_h)

            if idx % 2 == 1:
                self.ax.add_patch(
                    FancyBboxPatch((5.5, self.y - row_h), 89.0, row_h, boxstyle="square,pad=0", facecolor=CARD_BG, edgecolor="none")
                )
            for c_idx, (cell_lines, cx) in enumerate(zip(wrapped_cells, col_xs)):
                txt_y = self.y - 1.05
                for ln in cell_lines:
                    self.ax.text(
                        cx,
                        txt_y,
                        ln,
                        fontsize=fontsize,
                        fontweight="bold" if c_idx == 0 else "normal",
                        color=DARK_NAVY if c_idx == 0 else SLATE_700,
                        va="top",
                    )
                    txt_y -= line_h
            self.y -= row_h
        self.y -= 1.8


def build_pdf() -> Path:
    engine = DiabetesMLEngine()
    eda = engine.get_eda_summary()
    bench = engine.run_benchmark(test_size=0.2, n_splits=10, impute_strategy="mean", use_engineered_features=True)

    with PdfPages(str(OUT_PATH)) as pdf:
        doc = DocBuilder(pdf)

        # ==================== PAGE 1: OVERVIEW & ARCHITECTURE ====================
        doc.start_page(
            "1. Project Overview, Architecture & Technology Stack",
            "Executive Summary, End-to-End Request Flow, and Core Software & ML Stack",
        )

        doc.heading("1.1 Purpose & Clinical Vision of DiaPredict AI", gap_before=0.4)
        doc.paragraph(
            "DiaPredict AI is a full-stack clinical machine learning web studio built to estimate and explain Type-2 Diabetes risk from routine metabolic and physiological measurements. Rather than acting as an opaque black-box calculator, it pairs live probability scoring with patient-level explainability (XAI), interactive What-If counterfactual simulation, bulk patient CSV screening, 6-model stratified benchmarking, exploratory data analysis (EDA), persistent SQLite session archives, and automated vector A4 PDF reporting."
        )
        doc.paragraph(
            "The system is built on the Pima Indians Diabetes Dataset (diabetes.csv) comprising 768 patient records, 8 clinical measurements, and 1 binary ground-truth Outcome label (500 Non-Diabetic cases = 65.1%; 268 Diabetic cases = 34.9%). Preprocessing transformations—physiological zero imputation, interaction feature engineering, and z-score standardization—are shared consistently across single-patient inference, batch CSV scoring, and multi-model benchmarking."
        )

        doc.heading("1.2 Four-Tier System Architecture")
        arch_rows = [
            ["Presentation UI", "static/index.html, app.js, styles.css", "Responsive 5-tab SPA with dark/light theme, SVG gauge, ROC/EDA charts & debounced scoring."],
            ["HTTP API Server", "app.py (ThreadingHTTPServer)", "Concurrent stdlib REST server serving static files, JSON ML endpoints, sessions & PDF streams."],
            ["ML & XAI Engine", "ml_engine.py (DiabetesMLEngine)", "Loads diabetes_model.pkl + scaler.pkl; runs preprocessing, inference, XAI, counterfactuals & CV."],
            ["Storage & PDF", "storage.py, pdf_report.py", "Thread-safe SQLite repository (glucosense_history.db) with portable paths & Agg PDF rendering."],
        ]
        doc.table(
            ["Layer", "Module(s)", "Core Responsibilities"],
            arch_rows,
            [6.5, 23.0, 50.5],
            wrap_chars=[16, 28, 48],
            fontsize=7.3,
        )

        doc.heading("1.3 End-to-End Request & Data Flow Pipeline")
        boxes = [
            ("1. Browser UI", "Sliders, CSVs,\nFilter Controls", 6.0),
            ("2. REST API", "app.py\nJSON + Static", 24.5),
            ("3. Preprocess", "Zero Impute +\nScale + Inter.", 43.0),
            ("4. ML & XAI", "Predict + XAI\n+ What-Ifs", 61.5),
            ("5. Persist", "SQLite DB +\nA4 PDFs", 80.0),
        ]
        box_top = doc.y
        for b_title, b_sub, bx in boxes:
            doc.ax.add_patch(
                FancyBboxPatch((bx, box_top - 11.0), 14.5, 11.0, boxstyle="round,pad=0.2,rounding_size=0.9", facecolor=SOFT_BLUE, edgecolor=BLUE_ACCENT, linewidth=0.9)
            )
            doc.ax.text(bx + 7.25, box_top - 2.4, b_title, fontsize=7.5, fontweight="bold", color=DARK_NAVY, ha="center", va="top")
            doc.ax.text(bx + 7.25, box_top - 5.4, b_sub, fontsize=6.9, color=SLATE_700, ha="center", va="top")
            if bx < 75:
                doc.ax.annotate("", xy=(bx + 18.2, box_top - 5.5), xytext=(bx + 14.8, box_top - 5.5), arrowprops=dict(arrowstyle="->", color=BLUE_ACCENT, lw=1.4))
        doc.y = box_top - 13.5

        doc.card_box(
            "Design Philosophy: Zero-Bloat, Local-First Clinical Analytics",
            [
                "• Zero External Web Frameworks: Built purely on Python's ThreadingHTTPServer and vanilla HTML5/CSS3/ES6+ so the entire stack launches locally in seconds without Node.js or heavy cloud dependencies.",
                "• Reproducible & Auditable: Every prediction, batch run, benchmark, and PDF is tied to a named session in SQLite and can be restored verbatim across server restarts.",
            ],
            accent=BLUE_ACCENT,
        )

        # ==================== PAGE 2: TECH STACK & DATASET PROFILE ====================
        doc.start_page(
            "2. Technology Stack, ML Libraries & Dataset Foundation",
            "Software Libraries, Runtime Environment, and Pima Indians Diabetes Dataset Profile",
        )

        doc.heading("2.1 Core Software & Machine Learning Tools Used", gap_before=0.4)
        tools_rows = [
            ["Python 3.15 & venv", "Core runtime and isolated virtual environment executing the server, ML engine, and audit scripts."],
            ["scikit-learn 1.9.1", "Provides StandardScaler, Pipeline, StratifiedKFold, cross_val_score, metrics, and all 6 classifiers."],
            ["pandas & NumPy", "Tabular CSV/Excel parsing, vectorized NaN/zero handling, histograms, and Pearson correlation matrices."],
            ["SciPy & joblib", "Statistical computation and binary persistence of diabetes_model.pkl and scaler.pkl."],
            ["Matplotlib (Agg)", "Non-interactive vector PDF rendering via FigureCanvasPdf and PdfPages for clinical and project reports."],
            ["SQLite3 (stdlib)", "Relational database persistence across server restarts for sessions, diagnoses, tasks, and PDF records."],
            ["HTML5 / CSS3 / JS", "Zero-dependency frontend with interactive SVG gauges, ROC curves, histograms, scatter plots, and heatmaps."],
        ]
        doc.table(["Tool / Library", "Role in DiaPredict AI"], tools_rows, [6.5, 28.0], wrap_chars=[20, 68], fontsize=7.4)

        doc.heading("2.2 Dataset Foundation (diabetes.csv)", gap_before=1.0)
        doc.paragraph(
            "The analytical backbone is the Pima Indians Diabetes Dataset (768 female patients aged 21–81, 8 clinical measurements, 1 binary Outcome). Outcome = 1 (Diabetic) accounts for 268 records (34.9%), while Outcome = 0 (Non-Diabetic) accounts for 500 records (65.1%)."
        )
        ds_rows = [
            ["Total Records / Columns", "768 rows × 9 columns (8 raw clinical inputs + 1 Outcome target)"],
            ["Class Balance", "500 Negative (65.10%) vs. 268 Positive (34.90%) — mild imbalance handled via stratification"],
            ["Explicit Nulls / Duplicates", "0 explicit NaNs and 0 duplicate rows (missing values are hidden as 0s in 5 clinical columns)"],
            ["Strongest Linear Drivers", "Glucose (+0.467), BMI (+0.293), Age (+0.238), Pregnancies (+0.222), DPF (+0.174)"],
        ]
        doc.table(["Dataset Property", "Verified Observation"], ds_rows, [6.5, 31.0], wrap_chars=[24, 62], fontsize=7.4)

        # ==================== PAGE 3: FEATURES PART 1 ====================
        doc.start_page(
            "3. Detailed Feature Guide (Part 1: Diabetes Check & XAI)",
            "Interactive Risk Scoring, Clinical Guidance, Explainability, and What-If Simulation",
        )

        doc.heading("3.1 Workspace 1: Diabetes Check (Real-Time Patient Screening)", gap_before=0.4)
        doc.paragraph(
            "The primary workspace enables clinicians, researchers, and students to assess individual diabetes risk immediately. Every change to a slider, numeric field, decision cutoff, or zero-imputation toggle triggers a debounced request to POST /api/predict and updates the gauge, risk tier, XAI chart, and counterfactual cards in real time."
        )

        doc.bullet("3-Step Guided Onboarding Banner", "Displays a clear step-by-step workflow—(1) Enter Health Details, (2) View Risk Score, (3) Save or Download PDF—making clinical ML screening approachable without technical setup.")
        doc.bullet("Synchronized Sliders, Numeric Fields & Status Pills", "All 8 raw clinical parameters feature dual slider and numeric inputs with normal reference hints (e.g., Normal: 70–139 mg/dL) and live status badges (Normal, Borderline, High, or 0 -> Auto-fill).")
        doc.bullet("4 Curated Sample Patient Presets", "One-click preset chips load representative cases: Healthy / Low Risk, Borderline / Pre-Diabetic, Elevated Metabolic Risk, and Incomplete Labs (Zero Imputation) demonstrating automatic missing-value recovery.")
        doc.bullet("Dataset Ground-Truth Sampler", "Buttons for Random Patient, Sample Diabetic, and Sample Healthy sample real rows from diabetes.csv via GET /api/random-patient and reveal the actual Outcome badge for immediate accuracy checks.")
        doc.bullet("Patient Metadata & Advanced Controls", "Supports optional Patient Name / Case ID and Clinical Notes, an Auto-fill missing 0 values toggle, an adjustable Risk Cutoff slider (0.10–0.90), and live Glucose x BMI / Glucose x Age readouts.")

        doc.heading("3.2 Visual Risk Gauge, Stratification & Clinical Callout", gap_before=0.5)
        doc.card_box(
            "How Risk Scoring, Tiers & Cutoff Decisions Work",
            [
                "• Semi-Circular SVG Risk Gauge: Animates arc fill proportionally to predicted diabetes probability (0%–100%) and renders a live threshold tick mark at the chosen Risk Cutoff angle.",
                "• Three-Tier Risk Classification: Probabilities < 30.0% classify as Low Risk (green); 30.0%–59.9% classify as Moderate Risk (amber); >= 60.0% classify as High Risk (rose/red).",
                "• Cutoff-Driven Binary Verdict: Outputs 'Diabetes Positive' when probability >= threshold (default 0.50) and 'Diabetes Negative' otherwise, paired with plain-English clinical guidance.",
            ],
            accent=GREEN,
            fontsize=7.8,
            line_h=2.0,
            wrap_w=94,
        )

        doc.heading("3.3 Patient-Level Explainability (XAI) & What-If Counterfactuals", gap_before=0.5)
        doc.bullet("Local Feature Contributions Chart", "Ranks all 10 model features by absolute impact. For Logistic Regression, exact standardized log-odds contributions (w_j * z_j) are plotted—red bars increase risk and green bars decrease risk, annotated with feature value and z-score.")
        doc.bullet("Interactive What-If Counterfactual Cards", "Evaluates 4 modifiable scenarios starting from effective post-imputation values: 15% lower Glucose, BMI reduced by 4.0 kg/m^2, Blood Pressure stabilized at 75 mm Hg, and Insulin optimized to 110 uU/mL. Clicking any card previews the updated risk score.")
        doc.bullet("Permanent Save & Clinical PDF Export", "'Save Check' writes inputs, model metadata, and XAI results to SQLite (POST /api/diagnoses). 'Download PDF Report' renders a vector A4 clinical report in reports/ and streams it directly to the browser.")

        # ==================== PAGE 4: FEATURES PART 2 ====================
        doc.start_page(
            "4. Detailed Feature Guide (Part 2: Bulk CSV, Benchmarks, EDA & History)",
            "Population Screening, 6-Model Benchmarking, Dataset Explorer, and Persistent Archives",
        )

        doc.heading("4.1 Workspace 2: Bulk CSV Check (Batch Patient Screening)", gap_before=0.4)
        doc.bullet("CSV Upload & Full-Dataset Scoring", "Supports drag-and-drop CSV upload (POST /api/batch-predict), a 25-row downloadable sample template (GET /api/sample-csv), and 1-click scoring of all 768 dataset rows (GET /api/batch-dataset) with configurable threshold and imputation.")
        doc.bullet("Cohort Risk Breakdown & Ground-Truth Evaluation", "Renders a proportional Low / Moderate / High stacked risk bar, 4 cohort KPIs, and—whenever an 'Outcome' column is present—Accuracy, Precision, Recall, F1-Score, ROC-AUC, and a 2x2 Confusion Matrix.")
        doc.bullet("Row Inspection & Dual Export", "Filter by risk tier or search terms, click 'Inspect' on any record to load it into Diabetes Check, download scored results as CSV, or generate a formatted Batch Screening PDF report.")

        doc.heading("4.2 Workspace 3: Compare Models (6-Model Benchmark)", gap_before=0.5)
        doc.bullet("Configurable Experiment Settings", "Lets users vary Test Split (20%, 25%, 30%), Stratified CV Folds (5 or 10), Zero Imputation (Training Mean, Training Median, or None), and inclusion of engineered interaction features.")
        doc.bullet("Leaderboard, Multi-Model ROC & Interactive Thresholding", "Ranks all 6 models by ROC-AUC, plots overlaid SVG ROC curves, and updates a selected model's Confusion Matrix, Precision, Recall, F1, per-fold CV bars, and feature importances live as the threshold slider moves.")

        doc.heading("4.3 Workspace 4: Data Explorer (EDA)", gap_before=0.5)
        doc.bullet("Dataset Health KPIs & Outcome Drivers", "Displays shape (768 x 9), class split (268 Positive / 500 Negative), null/duplicate counts (0 / 0), and ranks all 8 raw features by Pearson correlation with Outcome.")
        doc.bullet("Histograms, Scatter Explorer, Heatmap & Zero Audit", "Provides an outcome-stratified 14-bin histogram, an interactive bivariate scatter plot across 768 points, a 9x9 correlation heatmap, a physiological zero-value audit table, and a searchable raw dataset table.")

        doc.heading("4.4 Workspace 5: Saved History & PDFs (Persistent Archive)", gap_before=0.5)
        doc.bullet("Session Management & Portable Persistence", "Automatically creates/resumes sessions via localStorage + SQLite (glucosense_history.db); supports starting new sessions, renaming, switching active context, and filtering records by session.")
        doc.bullet("PDF Reports, Diagnoses & Task Timeline", "Provides inline Preview & Download for all saved PDFs (with portable path fallback), full diagnosis restoration (inputs, threshold, imputation, model), deletion with cleanup, and a filterable task timeline.")

        # ==================== PAGE 5: PARAMETERS PART 1 ====================
        doc.start_page(
            "5. Patient Input Parameters & Clinical Rationale (1–4)",
            "Why Each Measurement Is Taken from the User, Clinical Meaning & Dataset Statistics",
        )

        doc.heading("5.1 Why Each Clinical Input Parameter Is Collected", gap_before=0.4)
        doc.paragraph(
            "Type-2 Diabetes is driven by progressive insulin resistance, pancreatic beta-cell stress, chronic hyperglycemia, and metabolic syndrome. Each parameter requested from the user captures a distinct biological, anthropometric, or familial risk factor used by the machine learning models."
        )

        params_p1 = [
            (
                "1. Pregnancies (Unit: count | Input Range: 0–20 | Normal Ref: 0–6 | Zero Valid: Yes)",
                [
                    "Clinical Reason Taken: Pregnancy induces temporary insulin resistance through placental hormones (human placental lactogen, cortisol, progesterone). Multiple pregnancies and prior gestational diabetes mellitus (GDM) significantly raise long-term risk of developing Type-2 Diabetes.",
                    "Dataset & Model Role: Mean = 3.85 (median = 3.0, range = 0–17). Because 0 pregnancies is biologically normal (111 rows = 14.45%), zeros are kept as-is. Pearson r with Outcome = +0.222; standardized Logistic Regression weight = +0.3683.",
                ],
                BLUE_ACCENT,
            ),
            (
                "2. Plasma Glucose — 2-Hour OGTT (Unit: mg/dL | Input Range: 0–250 | Normal Ref: 70–139 | Imputable Zero)",
                [
                    "Clinical Reason Taken: Measures plasma glucose 2 hours after a 75 g oral glucose tolerance test (OGTT). Directly quantifies how efficiently insulin clears blood sugar into muscle and fat tissues; values >= 140 mg/dL indicate impaired glucose tolerance and >= 200 mg/dL signal diabetes.",
                    "Dataset & Model Role: Strongest predictor in the cohort (Pearson r = +0.467; Logistic Regression weight = +1.2650). Five invalid 0s (0.65%) are auto-imputed to the training mean (121.70 mg/dL).",
                ],
                RED,
            ),
            (
                "3. Blood Pressure — Diastolic (Unit: mm Hg | Input Range: 0–140 | Normal Ref: 60–80 | Imputable Zero)",
                [
                    "Clinical Reason Taken: Diastolic pressure measures resting arterial resistance between heartbeats. Hypertension and Type-2 Diabetes frequently co-occur inside metabolic syndrome due to vascular endothelial dysfunction and hyperinsulinemia.",
                    "Dataset & Model Role: Thirty-five invalid 0s (4.56%) are auto-imputed to the training mean (72.15 mm Hg). Univariate correlation is +0.065; in the multivariate model it acts as a contextual adjustment (weight = -0.0488).",
                ],
                AMBER,
            ),
            (
                "4. Triceps Skinfold Thickness (Unit: mm | Input Range: 0–100 | Normal Ref: 10–40 | Imputable Zero)",
                [
                    "Clinical Reason Taken: Measured via calipers at the upper arm, triceps skinfold thickness estimates subcutaneous body fat reserves. Excess adipose tissue secretes free fatty acids and inflammatory adipokines that promote peripheral insulin resistance.",
                    "Dataset & Model Role: 227 missing zeros (29.56%) are auto-imputed to the training mean (29.06 mm). Univariate correlation = +0.075; standardized Logistic Regression weight = +0.0316.",
                ],
                GREEN,
            ),
        ]
        for title, lines, col in params_p1:
            doc.card_box(title, lines, accent=col, fontsize=7.85, line_h=2.25, wrap_w=93)

        # ==================== PAGE 6: PARAMETERS PART 2 ====================
        doc.start_page(
            "6. Patient Input Parameters, Engineered Indicators & Controls (5–8)",
            "Remaining Clinical Inputs, Interaction Terms, and User-Configurable Decision Controls",
        )

        params_p2 = [
            (
                "5. 2-Hour Serum Insulin (Unit: uU/mL | Input Range: 0–900 | Normal Ref: 16–166 | Imputable Zero)",
                [
                    "Clinical Reason Taken: Measures circulating insulin 2 hours after glucose intake. Elevated insulin reflects compensatory hyperinsulinemia caused by insulin resistance, whereas inadequate insulin alongside high glucose indicates beta-cell exhaustion.",
                    "Dataset & Model Role: Contains 374 missing zeros (48.70%), making imputation critical—zeros are replaced with the training mean (149.08 uU/mL). Raw Pearson correlation is +0.131; multivariate weight is -0.0537.",
                ],
                BLUE_ACCENT,
            ),
            (
                "6. Body Mass Index / BMI (Unit: kg/m^2 | Input Range: 0.0–70.0 | Normal Ref: 18.5–24.9 | Imputable Zero)",
                [
                    "Clinical Reason Taken: Quantifies body weight relative to height squared. Overweight (25–29.9) and obesity (>= 30) are major modifiable drivers of systemic insulin resistance and chronic metabolic inflammation.",
                    "Dataset & Model Role: Second strongest predictor overall (Pearson r = +0.293; Logistic Regression weight = +0.5452). Eleven invalid zeros (1.43%) are auto-imputed to the training mean (32.45 kg/m^2).",
                ],
                RED,
            ),
            (
                "7. Diabetes Pedigree Function / DPF (Unit: score | Input Range: 0.05–2.50 | Normal Ref: 0.08–0.65 | Zero Valid: Yes)",
                [
                    "Clinical Reason Taken: Summarizes genetic and familial diabetes susceptibility based on the number, relationship closeness, and diagnosis age of diabetic relatives, capturing inherited risk independent of current lab values.",
                    "Dataset & Model Role: Zero missing entries (range = 0.078–2.42, training mean = 0.48). Pearson r with Outcome = +0.174; Logistic Regression weight = +0.2236.",
                ],
                GREEN,
            ),
            (
                "8. Age (Unit: years | Input Range: 18–100 | Dataset Range: 21–81 | Zero Valid: No missing)",
                [
                    "Clinical Reason Taken: Type-2 Diabetes prevalence increases markedly with age due to declining insulin sensitivity, cumulative pancreatic beta-cell wear, and age-related changes in body composition.",
                    "Dataset & Model Role: Complete across all 768 records (training mean = 33.37 years, std = 11.82). Pearson r = +0.238; Logistic Regression weight = +0.5158.",
                ],
                AMBER,
            ),
        ]
        for title, lines, col in params_p2:
            doc.card_box(title, lines, accent=col, fontsize=7.85, line_h=2.25, wrap_w=93)

        doc.heading("6.1 Auto-Computed Interaction Features & User Decision Controls", gap_before=0.3)
        doc.bullet("GlucoseBMI (Glucose x BMI) & GlucoseAge (Glucose x Age)", "Computed automatically to capture compounding metabolic risk when elevated glucose coincides with high BMI (weight +0.2321) or older age (weight -0.4904, damping extreme linear extrapolation).")
        doc.bullet("Decision Threshold, Imputation Toggle & Case Metadata", "Threshold (0.10–0.90) tunes sensitivity vs specificity; the zero-imputation toggle controls missing-lab recovery; Patient Label and Notes personalize saved SQLite records and PDFs.")

        # ==================== PAGE 7: PREPROCESSING & PIPELINE ====================
        doc.start_page(
            "7. Data Preprocessing, Feature Engineering & Pipeline Design",
            "Physiological Zero Imputation, Standardization Math, and Leak-Free Pipelines",
        )

        doc.heading("7.1 Physiological Zero-Value Audit & Imputation Strategy", gap_before=0.4)
        doc.paragraph(
            "Although diabetes.csv reports 0 explicit NaN nulls and 0 duplicate rows, missing laboratory measurements were encoded as 0. Keeping 0 in columns such as Glucose, BloodPressure, SkinThickness, Insulin, or BMI is physiologically impossible and corrupts feature distributions. DiabetesPreprocessor replaces 0 with NaN in those 5 columns and imputes them using training-fold means (or medians)."
        )

        # Embed Zero-Value Audit Chart (y=0.60..0.755 => 84.8..106.8)
        chart_ax = doc.fig.add_axes([0.09, 0.60, 0.84, 0.155])
        chart_ax.set_facecolor(CARD_BG)
        z_feats = [z["feature"] for z in eda["zero_audit"]]
        z_pcts = [z["zero_pct"] for z in eda["zero_audit"]]
        z_cols = [RED if z["invalid_zero"] else BLUE_ACCENT for z in eda["zero_audit"]]
        bars = chart_ax.bar(z_feats, z_pcts, color=z_cols, width=0.55)
        chart_ax.set_title("Zero-Value Prevalence per Raw Feature in diabetes.csv (Red = Invalid Zero & Imputed)", fontsize=8.5, fontweight="bold", color=DARK_NAVY)
        chart_ax.set_ylabel("Zero % (of 768)", fontsize=7.5, color=SLATE_700)
        chart_ax.set_ylim(0, 58)
        chart_ax.tick_params(axis="x", labelsize=6.8, rotation=15)
        chart_ax.tick_params(axis="y", labelsize=7.4)
        chart_ax.grid(axis="y", linestyle="--", alpha=0.35)
        for spine in ("top", "right"):
            chart_ax.spines[spine].set_visible(False)
        for bar, pct in zip(bars, z_pcts):
            chart_ax.text(bar.get_x() + bar.get_width() / 2, pct + 1.2, f"{pct:.1f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=DARK_NAVY)

        doc.y = 78.2
        doc.heading("7.2 Z-Score Standardization (StandardScaler) & Training Statistics", gap_before=0.5)
        doc.paragraph(
            "Because clinical scales vary by orders of magnitude (DPF ~ 0.48 vs Glucose x Age ~ 4,163), all 10 features are standardized using StandardScaler: z = (x - mu_train) / sigma_train so every feature enters models with mean 0 and unit variance.",
            line_h=2.2,
        )

        scale_rows = []
        for fname, coef, mu, sd in zip(ALL_FEATURES, engine.saved_model.coef_[0], engine.saved_scaler.mean_, engine.saved_scaler.scale_):
            is_imp = "Yes (0->mean)" if fname in ("Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI") else ("Engineered" if fname in ("GlucoseBMI", "GlucoseAge") else "No")
            scale_rows.append([fname, is_imp, f"{mu:,.2f}", f"{sd:,.2f}", f"{coef:+.4f}"])
        doc.table(
            ["Model Feature", "Imputed / Type", "Train Mean (mu)", "Train Std (sigma)", "LogReg Weight"],
            scale_rows,
            [6.5, 31.0, 49.0, 66.0, 82.0],
            base_row_h=2.35,
            line_h=1.8,
            fontsize=7.05,
        )

        doc.heading("7.3 Leak-Free Pipeline Architecture", gap_before=0.2)
        doc.paragraph(
            "During benchmarking, DiabetesPreprocessor and StandardScaler sit inside scikit-learn's Pipeline([('prep', ...), ('scaler', ...), ('clf', ...)]). Imputation means/medians and scaler parameters are fit strictly inside each training split/fold and only transformed on held-out test folds, eliminating data leakage."
        )

        # ==================== PAGE 8: ML ALGORITHMS ====================
        doc.start_page(
            "8. Machine Learning Models & Algorithms Used",
            "Mathematical Intuition, Hyperparameters, and Saved Model Weights",
        )

        doc.heading("8.1 Default Production Model: Logistic Regression (diabetes_model.pkl)", gap_before=0.4)
        doc.paragraph(
            "The default model is a binary Logistic Regression classifier (C=1.0, L2 regularization, lbfgs solver, max_iter=500, intercept=-0.8784) trained on the 614-row stratified training split with zero imputation and interaction features. It computes log-odds z = b0 + sum(w_j * z_j) and maps them via the sigmoid function P(y=1|x) = 1 / (1 + exp(-z)) into calibrated risk probabilities."
        )

        # Embedded chart of Logistic Regression standardized weights (y=0.58..0.77 => 82.0..108.9)
        coef_ax = doc.fig.add_axes([0.23, 0.58, 0.70, 0.18])
        coef_ax.set_facecolor(CARD_BG)
        pairs = sorted(zip(ALL_FEATURES, engine.saved_model.coef_[0]), key=lambda kv: kv[1])
        c_names = [p[0] for p in pairs]
        c_vals = [float(p[1]) for p in pairs]
        c_colors = [RED if v >= 0 else GREEN for v in c_vals]
        coef_ax.barh(c_names, c_vals, color=c_colors, height=0.62)
        coef_ax.axvline(0, color=SLATE_500, linewidth=0.9)
        coef_ax.set_title("Saved Logistic Regression Standardized Coefficients (Red = Increases Risk, Green = Decreases)", fontsize=8.3, fontweight="bold", color=DARK_NAVY)
        coef_ax.tick_params(labelsize=7.2)
        coef_ax.grid(axis="x", linestyle="--", alpha=0.35)
        for spine in ("top", "right"):
            coef_ax.spines[spine].set_visible(False)

        doc.y = 75.5
        doc.heading("8.2 All Six Benchmark Classifiers Compared in DiaPredict AI")
        algos = [
            ("1. Logistic Regression (C=1.0, max_iter=1000)", "Parametric linear log-odds model. Fast, well-calibrated, directly interpretable, and achieves the highest 10-fold CV mean accuracy (79.16% +/- 4.28%) with strong ROC-AUC (0.8091)."),
            ("2. Random Forest (n_estimators=200, max_depth=5, min_samples_leaf=4)", "Bagged ensemble of 200 decision trees trained on bootstrap samples. Captures non-linear feature interactions while controlling depth to reduce overfitting; achieves top benchmark ROC-AUC (0.8146)."),
            ("3. Decision Tree (max_depth=4, min_samples_leaf=5, criterion='gini')", "Recursive binary splitting minimizing Gini impurity. Produces transparent clinical threshold rules and highest benchmark Recall (68.52%) and F1 (64.35%), though higher CV variance (6.03%)."),
            ("4. Support Vector Machine — SVM (kernel='rbf', C=1.0, probability=True)", "Constructs a maximum-margin boundary in radial basis function (RBF) kernel space with Platt-scaled probabilities. Achieves highest held-out Test Accuracy (74.03%) and Precision (65.91%)."),
            ("5. K-Nearest Neighbors — KNN (n_neighbors=7, weights='uniform')", "Instance-based classifier predicting via majority vote of the 7 closest patients in standardized Euclidean space (72.73% test accuracy, 0.7945 AUC)."),
            ("6. Gaussian Naive Bayes (var_smoothing=1e-9)", "Probabilistic Bayes classifier modeling per-class Gaussian likelihoods under conditional feature independence (72.73% test accuracy, 64.81% recall, 0.7794 AUC)."),
        ]
        for title, body in algos:
            doc.bullet(title, body, width=92, fontsize=7.95, line_h=2.22)

        # ==================== PAGE 9: VALIDATION & BENCHMARK ====================
        doc.start_page(
            "9. Model Validation, Evaluation Metrics & Benchmark Results",
            "Stratified Splitting, Cross-Validation, Clinical Metrics, and Empirical Leaderboard",
        )

        doc.heading("9.1 Validation Strategy & Classification Metrics", gap_before=0.4)
        doc.bullet("Stratified Train/Test Split & K-Fold CV", "train_test_split(..., stratify=y) and StratifiedKFold(n_splits=5 or 10, shuffle=True, random_state=42) preserve the exact 65.1% / 34.9% class distribution in every split and fold.")
        doc.bullet("Confusion Matrix (TN, FP, FN, TP) & Threshold Trade-offs", "Separates True Negatives, False Positives (unnecessary follow-ups), False Negatives (missed diabetes cases—clinically costliest), and True Positives. Lowering threshold increases Recall at the cost of Precision.")
        doc.bullet("Accuracy, Precision, Recall, F1 & ROC-AUC", "Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = harmonic mean of Precision & Recall, and ROC-AUC summarizes True Positive vs False Positive ranking quality across all thresholds.")

        doc.heading("9.2 Verified 6-Model Benchmark Leaderboard (20% Test, 10-Fold CV, Mean Impute)")
        bench_rows = [
            [
                f"#{i + 1}",
                r["model"],
                f"{r['auc']:.4f}",
                f"{r['test_accuracy_pct']}%",
                f"{r['cv_mean_pct']}% ± {r['cv_std_pct']}%",
                f"{r['train_accuracy_pct']}%",
                f"{r['precision_pct']}%",
                f"{r['recall_pct']}%",
                f"{r['f1_pct']}%",
            ]
            for i, r in enumerate(bench["leaderboard"])
        ]
        doc.table(
            ["Rank", "Model", "ROC-AUC", "Test Acc", "10-Fold CV", "Train Acc", "Precision", "Recall", "F1"],
            bench_rows,
            [6.2, 12.0, 31.0, 40.5, 49.5, 63.5, 72.5, 81.5, 89.0],
            base_row_h=3.1,
            fontsize=7.15,
        )

        # Embedded Benchmark Comparison Chart (y=0.14..0.38 => 19.8..53.7)
        b_ax = doc.fig.add_axes([0.11, 0.14, 0.81, 0.23])
        b_ax.set_facecolor(CARD_BG)
        m_names = [r["model"].replace("Logistic Regression", "LogReg").replace("Decision Tree", "DecTree").replace("Random Forest", "RandForest") for r in bench["leaderboard"]]
        aucs = [r["auc"] * 100.0 for r in bench["leaderboard"]]
        cvs = [r["cv_mean_pct"] for r in bench["leaderboard"]]
        tests = [r["test_accuracy_pct"] for r in bench["leaderboard"]]
        x_idx = np.arange(len(m_names))
        w = 0.25
        b_ax.bar(x_idx - w, aucs, width=w, label="ROC-AUC (x100)", color=BLUE_ACCENT)
        b_ax.bar(x_idx, cvs, width=w, label="10-Fold CV Acc (%)", color=GREEN)
        b_ax.bar(x_idx + w, tests, width=w, label="Held-out Test Acc (%)", color=AMBER)
        b_ax.set_xticks(x_idx)
        b_ax.set_xticklabels(m_names, fontsize=7.6)
        b_ax.set_ylim(55, 90)
        b_ax.set_ylabel("Score (%)", fontsize=7.8)
        b_ax.set_title("Benchmark Comparison Across All 6 Algorithms (20% Split, Mean Imputation, Engineered Features)", fontsize=8.5, fontweight="bold", color=DARK_NAVY)
        b_ax.legend(fontsize=7.3, loc="upper right")
        b_ax.grid(axis="y", linestyle="--", alpha=0.35)
        for spine in ("top", "right"):
            b_ax.spines[spine].set_visible(False)

        # ==================== PAGE 10: XAI, PERSISTENCE & PDF ====================
        doc.start_page(
            "10. Explainable AI (XAI), Persistence & Reporting Architecture",
            "Attribution Math, Counterfactual Simulation, SQLite Schema, and Vector PDFs",
        )

        doc.heading("10.1 Patient-Level Explainability (XAI) Mechanics", gap_before=0.4)
        doc.paragraph(
            "DiaPredict AI ensures every risk estimate is accompanied by human-readable justification inside _explain_single (ml_engine.py), adapting automatically to the active estimator:"
        )
        doc.bullet("Exact Log-Odds Attribution (Linear Models)", "When coef_ is available, each feature's contribution equals w_j * z_j in log-odds units relative to the training mean (z_j = 0). Positive values indicate risk-raising deviations and negative values indicate protective deviations.")
        doc.bullet("Baseline-Ablation Attribution (Non-Linear Models)", "For kernel or tree models without linear coefficients, each standardized feature z_j is sequentially ablated to 0.0 (training mean) and the probability delta (P_original - P_ablated) * 100 is reported.")

        doc.heading("10.2 What-If Counterfactual Simulation", gap_before=0.3)
        doc.paragraph(
            "In _generate_counterfactuals, the engine replaces missing-zero inputs with their effective imputed baseline first, then simulates 4 actionable clinical adjustments (15% lower Glucose, -4.0 kg/m^2 BMI, BP at 75 mm Hg, Insulin at 110 uU/mL) through the complete preprocessing + scaling + prediction pipeline, automatically updating GlucoseBMI and GlucoseAge."
        )

        doc.heading("10.3 Relational SQLite Persistence Schema (glucosense_history.db)", gap_before=0.3)
        schema_rows = [
            ["sessions", "id, title, started_at, last_active_at, notes", "Organizes clinical screenings and batch runs into named sessions."],
            ["diagnoses", "id, session_id, features_json, threshold, result_json", "Persists full inputs, active model, risk tier, and XAI results."],
            ["tasks", "id, session_id, task_type, title, summary, payload_json", "Unified timeline enabling 1-click restoration of past tasks."],
            ["reports", "id, session_id, diagnosis_id, report_type, file_name, file_path", "Tracks generated PDFs with portable REPORTS_DIR fallback."],
            ["custom_models", "id, name, algorithm, metrics_json, model_path, scaler_path", "Stores metadata and portable artifact paths for saved models."],
        ]
        doc.table(
            ["Table", "Key Columns", "Purpose"],
            schema_rows,
            [6.5, 22.0, 56.5],
            wrap_chars=[14, 38, 46],
            base_row_h=2.6,
            line_h=1.95,
            fontsize=7.1,
        )

        doc.heading("10.4 Vector A4 PDF Generation & Clinical Disclaimer", gap_before=0.2)
        doc.card_box(
            "Automated Clinical & Batch PDF Reporting (pdf_report.py)",
            [
                "• Clinical Risk Reports: Render vector A4 pages featuring patient/session metadata, risk probability bar with cutoff tick, raw vs imputed parameter table, embedded Matplotlib XAI chart, counterfactual table, and wrapped clinical notes.",
                "• Batch Screening Reports: Summarize cohort KPIs, ground-truth metrics (Accuracy, Precision, Recall, F1, AUC), a 3-tier distribution bar chart, and the top 15 highest-risk patient records.",
                "• Medical Disclaimer: DiaPredict AI is built for analytical, educational, and screening support only; it is not a certified medical diagnostic tool or substitute for qualified clinical evaluation.",
            ],
            accent=AMBER,
            fontsize=7.7,
            line_h=2.05,
            wrap_w=94,
        )

        doc.finish_page()

    return OUT_PATH


if __name__ == "__main__":
    out = build_pdf()
    print(f"Generated: {out} ({out.stat().st_size:,} bytes)")
