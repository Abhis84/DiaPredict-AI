"""
PDF Report Generator for DiaPredict AI.

Uses matplotlib's non-interactive PDF backend (Agg + FigureCanvasPdf) to
render vector-crisp A4 clinical risk assessment and batch screening PDFs
saved on disk and streamed directly to the user.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import textwrap
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import FigureCanvasPdf
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch

from ml_engine import FEATURE_METADATA, RAW_FEATURES


def _tier_colors(tier: str) -> tuple[str, str]:
    if tier == "Low Risk":
        return "#059669", "#d1fae5"
    if tier == "Moderate Risk":
        return "#d97706", "#fef3c7"
    return "#e11d48", "#ffe4e6"


def generate_clinical_pdf(
    output_path: Path,
    features: dict[str, Any],
    prediction_result: dict[str, Any],
    report_title: str = "Clinical Diabetes Risk Assessment",
    patient_label: str = "",
    notes: str = "",
    session_title: str = "",
    report_id: str = "",
) -> Path:
    """Render an A4 vector PDF report for a single patient diagnosis."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(8.27, 11.69), dpi=150, facecolor="#ffffff")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 141.4)
    ax.axis("off")

    # Header Banner
    ax.add_patch(FancyBboxPatch((0, 125.4), 100, 16, boxstyle="square,pad=0", facecolor="#0f172a", edgecolor="none"))
    ax.text(5.5, 135.2, "DIAPREDICT AI", color="#38bdf8", fontsize=9.5, fontweight="bold")
    ax.text(5.5, 130.6, report_title, color="#ffffff", fontsize=15.5, fontweight="bold")
    ax.text(
        5.5,
        127.3,
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}   |   Report ID: {report_id or 'N/A'}"
        + (f"   |   Session: {session_title}" if session_title else ""),
        color="#cbd5e1",
        fontsize=7.8,
    )

    # Patient & Model Metadata Strip
    patient_display = patient_label.strip() or "Anonymous Patient"
    model_name = prediction_result.get("model_used", {}).get("name", "Logistic Regression")
    ax.add_patch(
        FancyBboxPatch(
            (5, 117.2),
            90,
            6.2,
            boxstyle="round,pad=0.3,rounding_size=1.2",
            facecolor="#f8fafc",
            edgecolor="#cbd5e1",
            linewidth=0.8,
        )
    )
    ax.text(7, 120.9, f"Patient / Case: {patient_display}", color="#0f172a", fontsize=9.2, fontweight="bold")
    ax.text(7, 118.4, f"Active Model: {model_name}", color="#475569", fontsize=8.3)
    ax.text(
        93,
        120.9,
        f"Decision Threshold: {prediction_result.get('threshold', 0.5):.2f}",
        color="#0f172a",
        fontsize=8.6,
        ha="right",
        fontweight="bold",
    )

    # Risk Summary Box
    prob_pct = float(prediction_result.get("probability_pct", 0.0))
    tier = str(prediction_result.get("risk_tier", "Moderate Risk"))
    pred_label = str(prediction_result.get("prediction_label", ""))
    tier_fg, tier_bg = _tier_colors(tier)

    ax.add_patch(
        FancyBboxPatch(
            (5, 100.5),
            90,
            14.4,
            boxstyle="round,pad=0.3,rounding_size=1.4",
            facecolor="#f8fafc",
            edgecolor="#cbd5e1",
            linewidth=0.9,
        )
    )
    ax.text(7.5, 111.5, "RISK ASSESSMENT SUMMARY", color="#475569", fontsize=8.5, fontweight="bold")
    ax.text(7.5, 104.2, f"{prob_pct:.1f}%", color=tier_fg, fontsize=24, fontweight="bold")
    ax.text(28, 108.5, pred_label, color="#0f172a", fontsize=12.5, fontweight="bold")

    ax.add_patch(
        FancyBboxPatch(
            (28, 102.6),
            21,
            4.2,
            boxstyle="round,pad=0.2,rounding_size=1.0",
            facecolor=tier_bg,
            edgecolor=tier_fg,
            linewidth=0.8,
        )
    )
    ax.text(38.5, 104.7, tier.upper(), color=tier_fg, fontsize=8.2, fontweight="bold", ha="center", va="center")

    # Probability bar + threshold tick
    bar_x, bar_y, bar_w, bar_h = 54, 105.0, 38, 3.0
    ax.add_patch(FancyBboxPatch((bar_x, bar_y), bar_w, bar_h, boxstyle="round,pad=0,rounding_size=0.8", facecolor="#e2e8f0", edgecolor="none"))
    fill_w = max(0.8, min(bar_w, bar_w * (prob_pct / 100.0)))
    ax.add_patch(FancyBboxPatch((bar_x, bar_y), fill_w, bar_h, boxstyle="round,pad=0,rounding_size=0.8", facecolor=tier_fg, edgecolor="none"))
    th_x = bar_x + bar_w * float(prediction_result.get("threshold", 0.5))
    ax.plot([th_x, th_x], [bar_y - 0.9, bar_y + bar_h + 0.9], color="#0f172a", linewidth=1.5)
    ax.text(bar_x, bar_y - 2.3, "0%", fontsize=7.2, color="#64748b")
    ax.text(th_x, bar_y + bar_h + 1.4, "Cutoff", fontsize=7.0, color="#0f172a", ha="center")
    ax.text(bar_x + bar_w, bar_y - 2.3, "100%", fontsize=7.2, color="#64748b", ha="right")

    # Clinical Parameters Table
    ax.text(5.5, 96.4, "CLINICAL INPUT PARAMETERS & PREPROCESSING", color="#0f172a", fontsize=9.8, fontweight="bold")
    imputed_map = {item["feature"]: item["imputed"] for item in prediction_result.get("imputations", [])}

    ax.add_patch(FancyBboxPatch((5, 91.8), 90, 3.6, boxstyle="square,pad=0", facecolor="#e2e8f0", edgecolor="none"))
    ax.text(7, 93.6, "Parameter", fontsize=8.0, fontweight="bold", color="#0f172a", va="center")
    ax.text(44, 93.6, "Entered", fontsize=8.0, fontweight="bold", color="#0f172a", va="center")
    ax.text(58, 93.6, "Used by Model", fontsize=8.0, fontweight="bold", color="#0f172a", va="center")
    ax.text(74, 93.6, "Normal Reference", fontsize=8.0, fontweight="bold", color="#0f172a", va="center")

    y_row = 88.8
    processed = prediction_result.get("processed_features", {})
    for idx, col in enumerate(RAW_FEATURES):
        meta = FEATURE_METADATA[col]
        if idx % 2 == 1:
            ax.add_patch(FancyBboxPatch((5, y_row - 1.2), 90, 3.2, boxstyle="square,pad=0", facecolor="#f8fafc", edgecolor="none"))
        raw_val = features.get(col, meta["default"])
        used_val = processed.get(col, raw_val)
        imp_tag = " (imputed)" if col in imputed_map else ""
        ax.text(7, y_row + 0.3, f"{meta['label']} ({meta['unit']})", fontsize=7.8, color="#1e293b", va="center")
        ax.text(44, y_row + 0.3, f"{raw_val}", fontsize=7.8, color="#1e293b", va="center")
        ax.text(
            58,
            y_row + 0.3,
            f"{used_val}{imp_tag}",
            fontsize=7.8,
            color="#b45309" if col in imputed_map else "#0f172a",
            fontweight="bold" if col in imputed_map else "normal",
            va="center",
        )
        ax.text(74, y_row + 0.3, meta["normal_range"], fontsize=7.5, color="#475569", va="center")
        y_row -= 3.2

    if "GlucoseBMI" in processed:
        ax.text(
            7,
            y_row - 0.5,
            f"Engineered Interaction Features:   Glucose × BMI = {processed['GlucoseBMI']:,.1f}   |   Glucose × Age = {processed['GlucoseAge']:,.1f}",
            fontsize=7.8,
            color="#334155",
            fontweight="bold",
        )

    # Embedded XAI Feature Contributions Chart
    ax.text(5.5, 57.5, "PATIENT-LEVEL EXPLAINABILITY (TOP FEATURE CONTRIBUTIONS)", color="#0f172a", fontsize=9.8, fontweight="bold")
    contribs = prediction_result.get("contributions", [])[:8]
    chart_ax = fig.add_axes([0.23, 0.22, 0.70, 0.175])
    chart_ax.set_facecolor("#f8fafc")
    labels = [c["feature"] for c in reversed(contribs)]
    vals = [c["impact"] for c in reversed(contribs)]
    colors = ["#e11d48" if v >= 0 else "#059669" for v in vals]
    chart_ax.barh(labels, vals, color=colors, height=0.62)
    chart_ax.axvline(0, color="#64748b", linewidth=0.9)
    chart_ax.tick_params(axis="both", labelsize=7.5, colors="#1e293b")
    unit_lbl = contribs[0]["unit_type"] if contribs else "impact"
    chart_ax.set_xlabel(f"Contribution ({unit_lbl})  —  Red increases risk, Green decreases risk", fontsize=7.5, color="#475569")
    chart_ax.grid(axis="x", linestyle="--", alpha=0.35)
    for spine in ("top", "right"):
        chart_ax.spines[spine].set_visible(False)

    # Counterfactual Recommendations & Clinical Notes
    ax.text(5.5, 26.2, "WHAT-IF COUNTERFACTUAL SIMULATION", color="#0f172a", fontsize=9.8, fontweight="bold")
    cfs = prediction_result.get("counterfactuals", [])[:4]
    y_cf = 23.0
    if not cfs:
        ax.text(6.5, y_cf, "All evaluated modifiable parameters are already near target baseline values.", fontsize=8.0, color="#475569")
    else:
        for cf in cfs:
            delta = cf["delta_pct"]
            sign = "+" if delta > 0 else ""
            col_txt = "#059669" if delta <= 0 else "#e11d48"
            ax.text(6.5, y_cf, f"• {cf['title']} ({cf['from_value']} → {cf['to_value']})", fontsize=8.1, color="#1e293b")
            ax.text(
                94,
                y_cf,
                f"Projected Risk: {cf['new_probability_pct']}% ({sign}{delta}%)",
                fontsize=8.1,
                color=col_txt,
                fontweight="bold",
                ha="right",
            )
            y_cf -= 2.8

    if notes.strip():
        wrapped_notes = textwrap.wrap(notes.strip(), width=102)[:3]
        box_h = max(5.8, 2.8 + len(wrapped_notes) * 2.1)
        box_y = 6.2
        ax.add_patch(
            FancyBboxPatch(
                (5, box_y),
                90,
                box_h,
                boxstyle="round,pad=0.2,rounding_size=1.0",
                facecolor="#f8fafc",
                edgecolor="#cbd5e1",
                linewidth=0.7,
            )
        )
        ax.text(6.8, box_y + box_h - 1.5, "CLINICAL NOTES", fontsize=7.8, fontweight="bold", color="#334155")
        ax.text(6.8, box_y + box_h - 3.6, "\n".join(wrapped_notes), fontsize=7.6, color="#1e293b", va="top")

    # Footer
    ax.plot([5, 95], [4.6, 4.6], color="#cbd5e1", linewidth=0.7)
    ax.text(
        5,
        2.6,
        "Disclaimer: Generated by DiaPredict AI for analytical & educational screening support only; not a substitute for medical diagnosis.",
        fontsize=7.2,
        color="#64748b",
    )

    canvas = FigureCanvasPdf(fig)
    canvas.print_pdf(str(output_path))
    return output_path


def generate_batch_pdf(
    output_path: Path,
    batch_result: dict[str, Any],
    report_title: str = "Batch Diabetes Screening Report",
    session_title: str = "",
    report_id: str = "",
) -> Path:
    """Render an A4 PDF summary report for a batch screening run."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(8.27, 11.69), dpi=150, facecolor="#ffffff")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 141.4)
    ax.axis("off")

    ax.add_patch(FancyBboxPatch((0, 125.4), 100, 16, boxstyle="square,pad=0", facecolor="#0f172a", edgecolor="none"))
    ax.text(5.5, 135.2, "DIAPREDICT AI", color="#38bdf8", fontsize=9.5, fontweight="bold")
    ax.text(5.5, 130.6, report_title, color="#ffffff", fontsize=15.5, fontweight="bold")
    ax.text(
        5.5,
        127.3,
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}   |   Report ID: {report_id or 'N/A'}"
        + (f"   |   Session: {session_title}" if session_title else ""),
        color="#cbd5e1",
        fontsize=7.8,
    )

    model_name = batch_result.get("model_used", {}).get("name", "Model")
    ax.text(5.5, 120.5, f"Model Used: {model_name}   |   Decision Threshold: {batch_result.get('threshold', 0.5)}", fontsize=9.0, color="#0f172a", fontweight="bold")

    kpis = [
        ("Total Screened", str(batch_result.get("total_rows", 0))),
        ("Predicted Positive", f"{batch_result.get('positive_count', 0)} ({batch_result.get('positive_rate_pct', 0)}%)"),
        ("Predicted Negative", str(batch_result.get("negative_count", 0))),
        ("Mean Risk Score", f"{batch_result.get('avg_probability_pct', 0)}%"),
    ]
    x_pos = 5.5
    for lbl, val in kpis:
        ax.add_patch(FancyBboxPatch((x_pos, 107.0), 21.2, 10.5, boxstyle="round,pad=0.2,rounding_size=1.0", facecolor="#f8fafc", edgecolor="#cbd5e1"))
        ax.text(x_pos + 1.5, 114.6, lbl, fontsize=7.6, color="#64748b", fontweight="bold")
        ax.text(x_pos + 1.5, 109.8, val, fontsize=11.0, color="#0f172a", fontweight="bold")
        x_pos += 22.8

    ev = batch_result.get("evaluation")
    y_top = 101.0
    if ev:
        ax.text(5.5, y_top, "GROUND-TRUTH EVALUATION METRICS", fontsize=9.8, fontweight="bold", color="#0f172a")
        ax.text(
            5.5,
            y_top - 3.6,
            f"Accuracy: {ev['accuracy_pct']}%   |   Precision: {ev['precision_pct']}%   |   Recall: {ev['recall_pct']}%   |   F1: {ev['f1_pct']}%   |   ROC-AUC: {ev.get('auc', 'N/A')}",
            fontsize=8.8,
            color="#0f172a",
        )
        y_top -= 10.0

    # Distribution chart of risk tiers
    rows = batch_result.get("rows", [])
    tiers = ["Low Risk", "Moderate Risk", "High Risk"]
    counts = [sum(1 for r in rows if r.get("risk_tier") == t) for t in tiers]
    chart_ax = fig.add_axes([0.12, 0.50, 0.78, 0.16])
    chart_ax.bar(tiers, counts, color=["#059669", "#d97706", "#e11d48"], width=0.45)
    chart_ax.set_title("Batch Risk Tier Distribution", fontsize=9.5, fontweight="bold", color="#0f172a")
    chart_ax.set_ylabel("Patients", fontsize=8.2)
    chart_ax.tick_params(labelsize=8.2)
    for spine in ("top", "right"):
        chart_ax.spines[spine].set_visible(False)

    # Top Highest-Risk Records Table
    ax.text(5.5, 62.0, "TOP HIGHEST-RISK SCREENED RECORDS", fontsize=9.8, fontweight="bold", color="#0f172a")
    ax.add_patch(FancyBboxPatch((5, 57.5), 90, 3.3, boxstyle="square,pad=0", facecolor="#e2e8f0", edgecolor="none"))
    ax.text(7, 59.1, "Row #", fontsize=7.8, fontweight="bold", va="center")
    ax.text(17, 59.1, "Glucose", fontsize=7.8, fontweight="bold", va="center")
    ax.text(29, 59.1, "BMI", fontsize=7.8, fontweight="bold", va="center")
    ax.text(40, 59.1, "Age", fontsize=7.8, fontweight="bold", va="center")
    ax.text(50, 59.1, "BP", fontsize=7.8, fontweight="bold", va="center")
    ax.text(62, 59.1, "Risk %", fontsize=7.8, fontweight="bold", va="center")
    ax.text(76, 59.1, "Tier", fontsize=7.8, fontweight="bold", va="center")

    top_rows = sorted(rows, key=lambda r: r.get("probability_pct", 0), reverse=True)[:15]
    y_r = 54.6
    for i, r in enumerate(top_rows):
        if i % 2 == 1:
            ax.add_patch(FancyBboxPatch((5, y_r - 1.1), 90, 2.9, boxstyle="square,pad=0", facecolor="#f8fafc", edgecolor="none"))
        ax.text(7, y_r + 0.3, str(r["row"]), fontsize=7.6, va="center")
        ax.text(17, y_r + 0.3, str(r["Glucose"]), fontsize=7.6, va="center")
        ax.text(29, y_r + 0.3, str(r["BMI"]), fontsize=7.6, va="center")
        ax.text(40, y_r + 0.3, str(r["Age"]), fontsize=7.6, va="center")
        ax.text(50, y_r + 0.3, str(r["BloodPressure"]), fontsize=7.6, va="center")
        ax.text(62, y_r + 0.3, f"{r['probability_pct']:.1f}%", fontsize=7.6, fontweight="bold", va="center")
        ax.text(76, y_r + 0.3, str(r["risk_tier"]), fontsize=7.6, va="center")
        y_r -= 2.9

    ax.plot([5, 95], [4.6, 4.6], color="#cbd5e1", linewidth=0.7)
    ax.text(
        5,
        2.6,
        "Disclaimer: Generated by DiaPredict AI for analytical & educational screening support only.",
        fontsize=7.2,
        color="#64748b",
    )

    canvas = FigureCanvasPdf(fig)
    canvas.print_pdf(str(output_path))
    return output_path
