"""Generate a visual Reference Guide PDF with architecture, graphs, 2-person contributions, and descriptive explanations."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Wedge
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from ml_engine import DiabetesMLEngine  # noqa: E402

OUT_PATH = BASE_DIR / "DiaPredict_AI_Reference_Guide.pdf"

DARK_NAVY = "#0f172a"
SLATE_700 = "#334155"
SLATE_500 = "#64748b"
BORDER = "#cbd5e1"
CARD_BG = "#f8fafc"
SOFT_BLUE = "#e0f2fe"
BLUE = "#0284c7"
CYAN = "#38bdf8"
GREEN = "#059669"
AMBER = "#d97706"
RED = "#e11d48"


def new_page(title: str, subtitle: str, page_num: int, total_pages: int = 5):
    fig = Figure(figsize=(8.27, 11.69), dpi=150, facecolor="#ffffff")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 141.4)
    ax.axis("off")

    ax.add_patch(FancyBboxPatch((0, 127.2), 100, 14.2, boxstyle="square,pad=0", facecolor=DARK_NAVY, edgecolor="none"))
    ax.text(5.5, 136.8, "DIAPREDICT AI  —  TECHNICAL & VISUAL REFERENCE GUIDE", color=CYAN, fontsize=8.3, fontweight="bold")
    ax.text(5.5, 131.8, title, color="#ffffff", fontsize=13.5, fontweight="bold")
    ax.text(5.5, 128.6, subtitle, color="#cbd5e1", fontsize=7.9)

    ax.plot([5.5, 94.5], [5.4, 5.4], color=BORDER, linewidth=0.7)
    ax.text(5.5, 3.2, f"DiaPredict AI Reference Guide  •  Generated {datetime.now().strftime('%Y-%m-%d')}", fontsize=7.3, color=SLATE_500)
    ax.text(94.5, 3.2, f"Page {page_num} of {total_pages}", fontsize=7.5, fontweight="bold", color=SLATE_700, ha="right")
    return fig, ax


def heading(ax, y: float, text: str) -> float:
    ax.add_patch(FancyBboxPatch((5.5, y - 0.8), 1.3, 3.1, boxstyle="square,pad=0", facecolor=BLUE, edgecolor="none"))
    ax.text(8.0, y + 0.75, text, color=DARK_NAVY, fontsize=10.4, fontweight="bold", va="center")
    return y - 4.0


def explain_box(ax, y_top: float, title: str, text: str, accent: str = BLUE, wrap_w: int = 94) -> float:
    lines = textwrap.wrap(text, width=wrap_w)
    box_h = 4.4 + len(lines) * 2.25
    bot_y = y_top - box_h
    ax.add_patch(FancyBboxPatch((5.5, bot_y), 89.0, box_h, boxstyle="round,pad=0.25,rounding_size=0.9", facecolor=CARD_BG, edgecolor=BORDER, linewidth=0.75))
    ax.add_patch(FancyBboxPatch((5.5, bot_y), 1.0, box_h, boxstyle="square,pad=0", facecolor=accent, edgecolor="none"))
    ax.text(7.8, y_top - 1.5, title, fontsize=8.1, fontweight="bold", color=DARK_NAVY, va="top")
    cy = y_top - 4.0
    for ln in lines:
        ax.text(7.8, cy, ln, fontsize=7.65, color=SLATE_700, va="top")
        cy -= 2.25
    return bot_y - 2.2


def build_pdf() -> Path:
    engine = DiabetesMLEngine()
    eda = engine.get_eda_summary()
    bench = engine.run_benchmark(test_size=0.2, n_splits=10, impute_strategy="mean", use_engineered_features=True)
    sample_pred = engine.predict_single(
        {"Pregnancies": 2, "Glucose": 148, "BloodPressure": 72, "SkinThickness": 30, "Insulin": 120, "BMI": 33.6, "DiabetesPedigreeFunction": 0.5, "Age": 42}
    )

    with PdfPages(str(OUT_PATH)) as pdf:
        # ==================== PAGE 1: TOOLS, TECH & ARCHITECTURE ====================
        fig, ax = new_page(
            "1. Tools, Technologies & System Architecture",
            "End-to-End Pipeline Diagram, Explanation, and How Each Technology Is Implemented",
            1,
        )
        y = heading(ax, 122.0, "1.1 End-to-End Architecture & Data Flow Diagram")

        boxes = [
            ("Browser UI", "HTML5 / CSS3 / JS\nSVG Charts & Gauge", 6.0, SOFT_BLUE, BLUE),
            ("REST Server", "app.py\nThreadingHTTPServer", 24.5, "#ede9fe", "#7c3aed"),
            ("ML Engine", "ml_engine.py\nscikit-learn + joblib", 43.0, "#dcfce7", GREEN),
            ("PDF Engine", "pdf_report.py\nMatplotlib Agg", 61.5, "#fef3c7", AMBER),
            ("SQLite DB", "storage.py\nglucosense_history.db", 80.0, "#ffe4e6", RED),
        ]
        for title, sub, bx, bg, edge in boxes:
            ax.add_patch(FancyBboxPatch((bx, y - 11.5), 14.5, 11.5, boxstyle="round,pad=0.2,rounding_size=1.0", facecolor=bg, edgecolor=edge, linewidth=1.0))
            ax.text(bx + 7.25, y - 2.4, title, fontsize=7.8, fontweight="bold", color=DARK_NAVY, ha="center", va="top")
            ax.text(bx + 7.25, y - 5.5, sub, fontsize=6.8, color=SLATE_700, ha="center", va="top")
            if bx < 75:
                ax.annotate("", xy=(bx + 18.2, y - 5.75), xytext=(bx + 14.8, y - 5.75), arrowprops=dict(arrowstyle="->", color=DARK_NAVY, lw=1.3))
        y -= 13.8

        y = explain_box(
            ax,
            y,
            "Architecture Diagram Explanation",
            "When a user adjusts a slider or uploads a CSV in the Browser UI, JavaScript sends an asynchronous JSON request to app.py (ThreadingHTTPServer). The server routes it to DiabetesMLEngine (ml_engine.py), which imputes invalid 0s, computes interaction features (GlucoseBMI, GlucoseAge), scales values with StandardScaler, and runs Logistic Regression or Random Forest inference plus XAI attribution. Results are persisted in SQLite (storage.py) and optionally rendered into vector A4 PDFs (pdf_report.py).",
            accent=BLUE,
        )

        y = heading(ax, y, "1.2 Tools & Technologies Used (and How Each Is Done)")
        tools = [
            ("Python 3.15 + .venv", "Core runtime & isolated environment via requirements.txt and run_ui.bat (python app.py --open)."),
            ("http.server (stdlib)", "app.py runs ThreadingHTTPServer to serve static/ assets, JSON ML endpoints, and streaming PDFs."),
            ("pandas & NumPy", "Loads diabetes.csv (50,768 rows), handles zero imputation, GlucoseBMI/GlucoseAge, histograms & correlations."),
            ("scikit-learn", "DiabetesPreprocessor + StandardScaler + Pipeline; StratifiedKFold CV; LogisticRegression & RandomForest."),
            ("joblib", "Serializes & loads diabetes_model.pkl, scaler.pkl, diabetes_rf_model.pkl, and rf_scaler.pkl."),
            ("SQLite (sqlite3)", "storage.py manages 5 relational tables (sessions, diagnoses, tasks, reports, custom_models)."),
            ("Matplotlib (Agg)", "pdf_report.py uses FigureCanvasPdf to draw vector A4 clinical, batch & documentation PDFs."),
            ("HTML5 / CSS3 / JS", "Dependency-free 5-tab SPA with debounced fetch(), localStorage sessions, and inline SVG charts."),
        ]
        ax.add_patch(FancyBboxPatch((5.5, y - 3.2), 89.0, 3.4, boxstyle="square,pad=0", facecolor="#e2e8f0", edgecolor="none"))
        ax.text(7.0, y - 1.5, "Technology / Tool", fontsize=7.5, fontweight="bold", color=DARK_NAVY, va="center")
        ax.text(30.0, y - 1.5, "Use & Implementation in DiaPredict AI", fontsize=7.5, fontweight="bold", color=DARK_NAVY, va="center")
        y -= 3.5
        for i, (t_name, t_desc) in enumerate(tools):
            lines = textwrap.wrap(t_desc, width=68)
            rh = max(3.9, 1.3 + len(lines) * 2.1)
            if i % 2 == 1:
                ax.add_patch(FancyBboxPatch((5.5, y - rh), 89.0, rh, boxstyle="square,pad=0", facecolor=CARD_BG, edgecolor="none"))
            ax.text(7.0, y - 1.1, t_name, fontsize=7.3, fontweight="bold", color=DARK_NAVY, va="top")
            ty = y - 1.1
            for ln in lines:
                ax.text(30.0, ty, ln, fontsize=7.2, color=SLATE_700, va="top")
                ty -= 2.1
            y -= rh
        pdf.savefig(fig)

        # ==================== PAGE 2: GRAPHS PART 1 (GAUGE + XAI) ====================
        fig, ax = new_page(
            "2. Graphs & Curves Reference (Part 1: Gauge & Local XAI)",
            "Visual Examples and Detailed Explanations of Risk Gauge and Feature Contributions",
            2,
        )
        y = heading(ax, 122.0, "2.1 Risk Probability Gauge (Diabetes Check)")

        g_ax = fig.add_axes([0.10, 0.66, 0.34, 0.16])
        g_ax.set_xlim(-1.2, 1.2)
        g_ax.set_ylim(-0.15, 1.15)
        g_ax.axis("off")
        g_ax.add_patch(Wedge((0, 0), 1.0, 0, 180, width=0.22, facecolor="#e2e8f0", edgecolor="none"))
        prob = sample_pred["probability"]
        g_ax.add_patch(Wedge((0, 0), 1.0, 180 - 180 * prob, 180, width=0.22, facecolor=RED, edgecolor="none"))
        g_ax.text(0, 0.22, f"{sample_pred['probability_pct']:.1f}%", fontsize=14, fontweight="bold", color=DARK_NAVY, ha="center")
        g_ax.text(0, 0.04, sample_pred["risk_tier"], fontsize=8, fontweight="bold", color=RED, ha="center")

        ax.add_patch(FancyBboxPatch((47, 94.0), 47.0, 21.0, boxstyle="round,pad=0.3,rounding_size=1.0", facecolor=CARD_BG, edgecolor=BORDER))
        ax.text(49, 112.0, "Gauge Color Tiers & Cutoff", fontsize=8.4, fontweight="bold", color=DARK_NAVY)
        ax.text(49, 107.8, "• Low Risk (< 30%): Green arc", fontsize=7.7, color=GREEN, fontweight="bold")
        ax.text(49, 104.0, "• Moderate Risk (30% - 59.9%): Amber arc", fontsize=7.7, color=AMBER, fontweight="bold")
        ax.text(49, 100.2, "• High Risk (>= 60%): Rose/Red arc", fontsize=7.7, color=RED, fontweight="bold")
        ax.text(49, 96.0, "• Cutoff Tick: Marks decision threshold (default 0.50)", fontsize=7.5, color=SLATE_700)

        explain_box(
            ax,
            90.5,
            "How the Risk Gauge Works & How to Read It",
            "The semi-circular SVG arc has a fixed length of 276.46 units. JavaScript sets strokeDashoffset = 276.46 * (1 - probability), so the colored arc fills proportionally from 0% (left) to 100% (right). A tick mark is placed at angle pi * (1 - threshold) to show the active cutoff. If the filled arc crosses the cutoff tick, the patient is classified as Diabetes Positive; otherwise Diabetes Negative.",
            accent=RED,
        )

        y = heading(ax, 70.5, "2.2 Local XAI Feature Contributions Bar Chart")
        xai_ax = fig.add_axes([0.23, 0.28, 0.70, 0.18])
        xai_ax.set_facecolor(CARD_BG)
        contribs = sample_pred["contributions"][:8]
        xai_ax.barh([c["feature"] for c in reversed(contribs)], [c["impact"] for c in reversed(contribs)], color=[RED if c["impact"] >= 0 else GREEN for c in reversed(contribs)], height=0.6)
        xai_ax.axvline(0, color=SLATE_500, lw=0.9)
        xai_ax.set_title("Sample Patient XAI Contributions (Red = Increases Risk, Green = Decreases)", fontsize=8.4, fontweight="bold", color=DARK_NAVY)
        xai_ax.tick_params(labelsize=7.2)
        for sp in ("top", "right"):
            xai_ax.spines[sp].set_visible(False)

        explain_box(
            ax,
            34.0,
            "How Local XAI Attribution Works & How to Read It",
            "This chart explains WHY the model produced its score for a specific patient. For Logistic Regression, each bar shows the exact standardized log-odds contribution (w_j * z_j). For Random Forest, it uses baseline ablation: setting each feature to its training mean (z_j = 0) and measuring the % probability shift. Red bars extending right push risk higher (e.g., high Glucose or BMI), while green bars extending left lower risk. Bars are sorted by absolute magnitude.",
            accent=BLUE,
        )
        pdf.savefig(fig)

        # ==================== PAGE 3: GRAPHS PART 2 (BATCH + ROC) ====================
        fig, ax = new_page(
            "3. Graphs & Curves Reference (Part 2: Batch Tiers & ROC Curve)",
            "Cohort Risk Distribution and Multi-Model ROC Curve Comparison",
            3,
        )
        y = heading(ax, 122.0, "3.1 Bulk CSV Risk Group Breakdown & Tier Distribution")
        b_ax = fig.add_axes([0.14, 0.65, 0.74, 0.17])
        b_ax.set_facecolor(CARD_BG)
        b_ax.bar(["Low Risk (<30%)", "Moderate (30-59.9%)", "High Risk (>=60%)"], [52.1, 14.8, 33.1], color=[GREEN, AMBER, RED], width=0.45)
        b_ax.set_ylabel("Cohort Share (%)", fontsize=7.8)
        b_ax.set_title("Example Batch Risk Tier Distribution", fontsize=8.5, fontweight="bold", color=DARK_NAVY)
        b_ax.tick_params(labelsize=7.5)
        for sp in ("top", "right"):
            b_ax.spines[sp].set_visible(False)

        explain_box(
            ax,
            85.5,
            "How the Batch Distribution Chart Works & How to Read It",
            "When a CSV file (or the full 50,768-row dataset) is scored, every patient receives a predicted probability. Rows are grouped into Low Risk (<30%), Moderate Risk (30%-59.9%), and High Risk (>=60%). The UI renders a proportional stacked bar using (tier_count / total_rows) * 100%, while the Batch PDF renders this bar chart so clinicians can immediately see the high-risk proportion of the screened population.",
            accent=GREEN,
        )

        y = heading(ax, 63.0, "3.2 Multi-Model ROC Curve Comparison (Compare Models)")
        roc_ax = fig.add_axes([0.12, 0.25, 0.78, 0.18])
        roc_ax.set_facecolor(CARD_BG)
        colors = ["#0284c7", "#7c3aed", GREEN, AMBER, RED, "#ec4899"]
        for idx, c in enumerate(bench["roc_curves"]):
            pts = c["points"]
            roc_ax.plot([p["fpr"] for p in pts], [p["tpr"] for p in pts], lw=1.6, color=colors[idx % len(colors)], label=f"{c['model']} ({c['auc']:.3f})")
        roc_ax.plot([0, 1], [0, 1], "--", color=SLATE_500, lw=1.0)
        roc_ax.set_xlabel("False Positive Rate", fontsize=7.5)
        roc_ax.set_ylabel("True Positive Rate", fontsize=7.5)
        roc_ax.set_title("6-Model ROC Curve Comparison", fontsize=8.5, fontweight="bold", color=DARK_NAVY)
        roc_ax.legend(fontsize=6.7, loc="lower right")
        roc_ax.tick_params(labelsize=7.1)
        for sp in ("top", "right"):
            roc_ax.spines[sp].set_visible(False)

        explain_box(
            ax,
            29.5,
            "How the ROC Curve Works & How to Read It",
            "Generated by sklearn.metrics.roc_curve(y_test, test_prob) across all 6 benchmark models, the ROC curve plots True Positive Rate (Recall/Sensitivity) on the Y-axis against False Positive Rate (1 - Specificity) on the X-axis across every possible threshold from 0 to 1. The dashed diagonal represents random guessing (AUC = 0.50). Curves bowing closer to the top-left corner indicate stronger separation between diabetic and non-diabetic patients.",
            accent=AMBER,
        )
        pdf.savefig(fig)

        # ==================== PAGE 4: GRAPHS PART 3 (EDA) ====================
        fig, ax = new_page(
            "4. Graphs & Curves Reference (Part 3: EDA Visuals)",
            "Outcome-Stratified Histograms, Correlation Heatmap, and Scatter Explorer",
            4,
        )
        y = heading(ax, 122.0, "4.1 EDA Histogram & Correlation Heatmap")

        h_ax = fig.add_axes([0.10, 0.63, 0.38, 0.18])
        h_ax.set_facecolor(CARD_BG)
        dist = eda["distributions"]["Glucose"]
        x_i = np.arange(len(dist["bins"]))
        h_ax.bar(x_i - 0.18, dist["negative"], width=0.36, color=CYAN, label="No Diabetes (0)")
        h_ax.bar(x_i + 0.18, dist["positive"], width=0.36, color=RED, label="Diabetes (1)")
        h_ax.set_title("Glucose Distribution by Outcome", fontsize=8.2, fontweight="bold", color=DARK_NAVY)
        h_ax.legend(fontsize=6.5)
        h_ax.tick_params(labelsize=6.5)
        for sp in ("top", "right"):
            h_ax.spines[sp].set_visible(False)

        hm_ax = fig.add_axes([0.55, 0.63, 0.38, 0.18])
        mat = np.array(eda["correlation_matrix"])
        hm_ax.imshow(mat, cmap="RdBu_r", vmin=-1, vmax=1)
        short_cols = [c[:5] for c in eda["columns"]]
        hm_ax.set_xticks(range(len(short_cols)))
        hm_ax.set_xticklabels(short_cols, fontsize=5.8, rotation=45)
        hm_ax.set_yticks(range(len(short_cols)))
        hm_ax.set_yticklabels(short_cols, fontsize=5.8)
        hm_ax.set_title("9x9 Pearson Correlation Heatmap", fontsize=8.2, fontweight="bold", color=DARK_NAVY)

        y = explain_box(
            ax,
            82.5,
            "How the EDA Histogram Works & How to Read It",
            "Computed via np.histogram(..., bins=14) on the full dataset, the histogram compares the frequency distribution of Non-Diabetic (Outcome=0, cyan) vs. Diabetic (Outcome=1, red) patients across 14 equal-width bins. A visible rightward shift of the red bars (as seen in Glucose) indicates that higher values of that measurement are strongly associated with diabetes.",
            accent=CYAN,
        )

        y = explain_box(
            ax,
            y,
            "How the Correlation Heatmap Works & How to Read It",
            "Computed via df.corr(numeric_only=True), the 9x9 matrix measures linear Pearson correlation (-1.0 to +1.0) between every pair of features and Outcome. Deep blue cells indicate strong positive correlation (e.g., Glucose with Outcome), while red cells indicate negative correlation. In the web UI, cell opacity scales with min(0.85, |corr| * 0.85) for instant visual scanning.",
            accent=RED,
        )

        y = heading(ax, y - 1.0, "4.2 Additional Diagnostic Visuals in the App")
        y = explain_box(
            ax,
            y,
            "EDA Scatter Plot, 10-Fold CV Bars & Global Feature Importance",
            "• EDA Scatter Plot: Maps any two selected features linearly onto SVG <circle> coordinates (up to 1,500 sampled points), colored by Outcome so users can inspect class separation.\n• 10-Fold CV Bars: Plots cross_val_score accuracy % for each of the 10 stratified folds to verify model stability.\n• Global Feature Importance: Normalizes |coef_| (linear models) or tree feature_importances_ to sum to 100%, showing which features drive predictions overall.",
            accent=BLUE,
        )
        pdf.savefig(fig)

        # ==================== PAGE 5: 2-PERSON CONTRIBUTION ====================
        fig, ax = new_page(
            "5. 2-Person Team Contribution & Module Ownership",
            "Division of Responsibilities Across Backend ML, Frontend UI, Persistence & PDFs",
            5,
        )
        y = heading(ax, 122.0, "5.1 Module Ownership Diagram")

        ax.add_patch(FancyBboxPatch((5.5, 58.0), 42.5, 56.0, boxstyle="round,pad=0.3,rounding_size=1.2", facecolor=SOFT_BLUE, edgecolor=BLUE, linewidth=1.1))
        ax.text(26.75, 110.5, "PERSON 1", fontsize=10.5, fontweight="bold", color=BLUE, ha="center")
        ax.text(26.75, 106.5, "ML, Data Pipeline & Backend API", fontsize=8.8, fontweight="bold", color=DARK_NAVY, ha="center")
        p1_items = [
            "• Notebook & Data (lgstc-rgrsn.ipynb, diabetes.csv):",
            "  EDA, zero-imputation, interaction features,",
            "  and 50,768-row dataset augmentation.",
            "• ML Engine (ml_engine.py):",
            "  DiabetesPreprocessor, StandardScaler + Pipeline,",
            "  Logistic Regression & Random Forest models,",
            "  XAI (_explain_single), counterfactuals,",
            "  batch CSV scoring & 6-model benchmark.",
            "• Web Server & Setup (app.py, run_ui.bat):",
            "  ThreadingHTTPServer REST API endpoints",
            "  and .venv / requirements.txt setup.",
        ]
        py = 100.5
        for ln in p1_items:
            ax.text(7.5, py, ln, fontsize=7.6, color=SLATE_700, fontweight="bold" if ln.startswith("•") else "normal")
            py -= 3.6

        ax.add_patch(FancyBboxPatch((52.0, 58.0), 42.5, 56.0, boxstyle="round,pad=0.3,rounding_size=1.2", facecolor="#dcfce7", edgecolor=GREEN, linewidth=1.1))
        ax.text(73.25, 110.5, "PERSON 2", fontsize=10.5, fontweight="bold", color=GREEN, ha="center")
        ax.text(73.25, 106.5, "Frontend UI, Graphs, DB & PDFs", fontsize=8.8, fontweight="bold", color=DARK_NAVY, ha="center")
        p2_items = [
            "• Frontend UI (static/index.html, app.js, styles.css):",
            "  5-tab responsive SPA, dark/light themes,",
            "  debounced live scoring & session controls.",
            "• Interactive Visuals:",
            "  SVG risk gauge, XAI bars, ROC curve,",
            "  EDA histograms, scatter plot & heatmap.",
            "• SQLite Persistence (storage.py):",
            "  5-table schema (sessions, diagnoses, tasks,",
            "  reports, custom_models) & portable paths.",
            "• PDF Reporting (pdf_report.py):",
            "  Vector A4 clinical, batch & reference PDFs.",
        ]
        py = 100.5
        for ln in p2_items:
            ax.text(54.0, py, ln, fontsize=7.6, color=SLATE_700, fontweight="bold" if ln.startswith("•") else "normal")
            py -= 3.6

        y = heading(ax, 51.0, "5.2 How Both Parts Integrate")
        explain_box(
            ax,
            y,
            "Team Integration & Verification Workflow",
            "Person 1's REST API (app.py) and ML Engine (ml_engine.py) expose clean JSON contracts (/api/predict, /api/batch-predict, /api/benchmark, /api/eda) that Person 2's frontend (app.js) consumes to render live SVG charts and manage SQLite sessions (storage.py). Both contributors jointly verified end-to-end persistence, PDF generation, and API health using scratch/audit_errors.py and scratch/verify_persistence.py.",
            accent=GREEN,
        )
        pdf.savefig(fig)

    return OUT_PATH


if __name__ == "__main__":
    out = build_pdf()
    print(f"Generated: {out} ({out.stat().st_size:,} bytes)")
