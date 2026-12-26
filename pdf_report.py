"""
pdf_report.py
Builds a downloadable PDF report (model fit, decomposition, scenario, insights,
caveats & assumptions) from the outputs of mmm_core.py.
"""
from __future__ import annotations

import io
import tempfile
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from fpdf import FPDF

PRIMARY = (31, 56, 100)
ACCENT = (198, 40, 40)
GREY = (90, 90, 90)


class Report(FPDF):
    def header(self):
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(*GREY)
        self.cell(0, 8, "Price & Promotion Model - Insights Report", align="L")
        self.cell(0, 8, f"Page {self.page_no()}", align="R", new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 7)
        self.set_text_color(*GREY)
        self.cell(0, 8, "Generated automatically. Review the Caveats & Assumptions section before use.", align="C")

    def h1(self, text):
        self.set_font("Helvetica", "B", 15)
        self.set_text_color(*PRIMARY)
        self.cell(0, 10, text, new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(*PRIMARY)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(4)

    def h2(self, text):
        self.set_font("Helvetica", "B", 12)
        self.set_text_color(*PRIMARY)
        self.cell(0, 8, text, new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def body(self, text, size=10):
        self.set_font("Helvetica", "", size)
        self.set_text_color(20, 20, 20)
        self.multi_cell(0, 5.5, text)
        self.ln(1)

    def bullet(self, text):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(20, 20, 20)
        self.set_x(self.l_margin + 4)
        self.multi_cell(self.w - self.l_margin - self.r_margin - 4, 5.5, f"-  {text}")

    def table(self, df: pd.DataFrame, col_widths=None, number_format="{:,.1f}"):
        n_cols = len(df.columns) + 1
        total_w = self.w - self.l_margin - self.r_margin
        if col_widths is None:
            first_w = total_w * 0.34
            other_w = (total_w - first_w) / len(df.columns)
            col_widths = [first_w] + [other_w] * len(df.columns)
        self.set_font("Helvetica", "B", 8.5)
        self.set_fill_color(*PRIMARY)
        self.set_text_color(255, 255, 255)
        self.cell(col_widths[0], 7, "", border=1, fill=True)
        for j, c in enumerate(df.columns):
            self.cell(col_widths[j + 1], 7, str(c)[:28], border=1, align="C", fill=True)
        self.ln()
        self.set_font("Helvetica", "", 8.5)
        self.set_text_color(20, 20, 20)
        for i, (idx, row) in enumerate(df.iterrows()):
            self.set_fill_color(245, 245, 245) if i % 2 else self.set_fill_color(255, 255, 255)
            self.cell(col_widths[0], 6.5, str(idx)[:40], border=1, fill=True)
            for j, v in enumerate(row):
                txt = number_format.format(v) if isinstance(v, (int, float)) else str(v)
                self.cell(col_widths[j + 1], 6.5, txt, border=1, align="C", fill=True)
            self.ln()
        self.ln(3)


def _save_chart(fig) -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    fig.savefig(tmp.name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return tmp.name


def _fit_chart(df: pd.DataFrame, r2: float, mape: float):
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.plot(df["week"], df["eq_vol"], label="Actual", color="#1f3864", linewidth=1.8)
    ax.plot(df["week"], df["pred_eq_vol"], label="Model Predicted", color="#c62828", linestyle="--", linewidth=1.8)
    ax.set_title(f"Actual vs. Predicted Weekly Volume  (R²={r2:.2f}, MAPE={mape:.1f}%)", fontsize=10)
    ax.legend(fontsize=8)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    return _save_chart(fig)


def _stacked_chart(summary: pd.DataFrame):
    """Base volume at the bottom, promo incremental stacked on top (in millions)."""
    years = [str(y) for y in summary.index]
    base = summary["MMM_Base_EQ"] / 1e6
    incr = summary["MMM_Promo_Incr_EQ"] / 1e6
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    b1 = ax.bar(years, base, width=0.5, color="#1f3864", label="Base")
    b2 = ax.bar(years, incr, width=0.5, bottom=base, color="#f28e2b", label="Promo incremental")
    total = base + incr
    ax.bar_label(b1, labels=[f"{v:,.1f}M" for v in base], label_type="center", color="white", fontsize=8)
    ax.bar_label(b2, labels=[f"{v:,.1f}M ({v / t:.1%})" for v, t in zip(incr, total)], label_type="center", fontsize=8)
    for i, t in enumerate(total):
        ax.text(i, t, f"Total {t:,.1f}M", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_ylim(0, total.max() * 1.15)
    ax.set_ylabel("EQ volume (millions)", fontsize=8)
    ax.set_title("Base vs. Promo Incremental Volume (model estimate)", fontsize=10)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    return _save_chart(fig)


def _waterfall_chart(due_to, total_from, total_to, year_from, year_to):
    labels = [str(year_from)] + list(due_to.index) + [str(year_to)]
    values = [total_from] + list(due_to.values) + [total_to]
    running = total_from
    bottoms = [0]
    for v in due_to.values:
        bottoms.append(running if v >= 0 else running + v)
        running += v
    bottoms.append(0)
    heights = [total_from] + [abs(v) for v in due_to.values] + [total_to]
    colors = ["#1f3864"] + ["#2e7d32" if v >= 0 else "#c62828" for v in due_to.values] + ["#1f3864"]

    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    ax.bar(range(len(labels)), heights, bottom=bottoms, color=colors, width=0.6, edgecolor="black")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([l.replace(" ", "\n") for l in labels], rotation=0, fontsize=6.3)
    ax.set_title(f"Volume Bridge: {year_from} -> {year_to}", fontsize=10)
    fig.tight_layout()
    return _save_chart(fig)


def build_pdf(
    brand_label: str,
    diagnostics: dict,
    fit_result: dict,
    decomposition_summary: pd.DataFrame,
    waterfall: tuple,
    scenario_table: pd.DataFrame | None,
    inert_levers: list,
    insights: list,
    recommendations: list,
    caveats: list,
    year_from: int,
    year_to: int,
    scenario_inputs: dict | None = None,
) -> bytes:
    due_to, total_from, total_to, total_diff = waterfall
    pdf = Report(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=16)

    # --- Cover ---
    pdf.add_page()
    pdf.set_fill_color(*PRIMARY)
    pdf.rect(0, 0, pdf.w, 55, style="F")
    pdf.set_y(16)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 22)
    pdf.cell(0, 12, "Price & Promotion Model", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 13)
    pdf.cell(0, 10, "Insights & Recommendations Report", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_y(65)
    pdf.set_text_color(20, 20, 20)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 8, f"Brand / Dataset: {brand_label}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, f"History: {diagnostics['n_weeks']} weeks across {diagnostics['n_years']} calendar year(s)", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, f"Generated: {date.today().isoformat()}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(10)
    pdf.set_font("Helvetica", "I", 9.5)
    pdf.set_text_color(*GREY)
    pdf.multi_cell(0, 5.5, "This report is generated by an automated sign-constrained log-log marketing-mix "
                           "model with cross-validated regularization. It is intended to support, not replace, "
                           "commercial judgment. See 'Caveats & Assumptions' before acting on any figure in this report.")

    # --- Model Fit ---
    pdf.add_page()
    pdf.h1("1. Model Fit & Reliability")
    pdf.body(
        f"In-sample fit: R² = {fit_result['r2']:.3f}, MAPE = {fit_result['mape']:.2f}%.\n"
        + (f"Realistic out-of-sample accuracy (walk-forward cross-validation): MAPE ~ {fit_result['oos_mape']:.2f}%. "
           if fit_result.get("oos_mape") else "")
        + f"Regularization strength (ridge alpha) used: {fit_result['alpha']:.3g}"
          f"{' (selected automatically via cross-validation)' if fit_result.get('oos_mape') else ' (manually specified)'}."
    )
    pdf.image(_fit_chart(fit_result["df"], fit_result["r2"], fit_result["mape"]), w=pdf.w - pdf.l_margin - pdf.r_margin)

    pdf.h2("Estimated Coefficients (log-scale elasticities / semi-elasticities)")
    coef_df = fit_result["coefs"].rename("value").to_frame()
    pdf.table(coef_df, number_format="{:.4f}")

    # --- Decomposition ---
    pdf.add_page()
    pdf.h1("2. Volume Decomposition")
    pdf.body("Annual split between unpromoted base volume and promotion-driven incremental volume:")
    pdf.image(_stacked_chart(decomposition_summary), w=pdf.w - pdf.l_margin - pdf.r_margin)
    pdf.ln(2)
    # Volumes in millions with short headers, so the columns stay readable.
    short = pd.DataFrame({
        "Actual (M)": decomposition_summary["Actual_EQ"] / 1e6,
        "Model (M)": decomposition_summary["Predicted_EQ"] / 1e6,
        "Base (M)": decomposition_summary["MMM_Base_EQ"] / 1e6,
        "Incr. (M)": decomposition_summary["MMM_Promo_Incr_EQ"] / 1e6,
        "Nielsen base": decomposition_summary["Nielsen_Base_EQ"] / 1e6,
        "Model incr %": decomposition_summary["MMM_%_Incremental"],
        "Nielsen incr %": decomposition_summary["Nielsen_%_Incremental"],
    })
    first = 16
    other = (pdf.w - pdf.l_margin - pdf.r_margin - first) / len(short.columns)
    pdf.table(short, col_widths=[first] + [other] * len(short.columns), number_format="{:,.1f}")

    pdf.h2(f"Year-over-Year Volume Bridge ({year_from} -> {year_to})")
    pdf.image(_waterfall_chart(due_to, total_from, total_to, year_from, year_to),
              w=pdf.w - pdf.l_margin - pdf.r_margin)

    # --- Scenario ---
    if scenario_table is not None:
        pdf.add_page()
        pdf.h1("3. Forward-Looking Scenario Simulation")
        if scenario_inputs:
            lines = ", ".join(f"{k}: {v}" for k, v in scenario_inputs.items())
            pdf.body(f"Assumptions entered by user - {lines}")
        pdf.table(scenario_table, number_format="{:,.1f}")
        if inert_levers:
            pdf.set_text_color(*ACCENT)
            pdf.set_font("Helvetica", "B", 10)
            pdf.multi_cell(0, 5.5, "Note: the following scenario input(s) had NO effect on this simulation because "
                                   "they could not be reliably estimated from the uploaded data: " + ", ".join(inert_levers) + ".")
            pdf.set_text_color(20, 20, 20)
            pdf.ln(2)

    # --- Insights & Recommendations ---
    pdf.add_page()
    pdf.h1("4. Key Insights")
    for i in insights:
        pdf.bullet(i)
    pdf.ln(3)
    pdf.h1("5. Recommendations")
    for r in recommendations:
        pdf.bullet(r)

    # --- Caveats ---
    pdf.add_page()
    pdf.h1("6. Caveats & Assumptions")
    for c in caveats:
        pdf.bullet(c)

    return bytes(pdf.output())
