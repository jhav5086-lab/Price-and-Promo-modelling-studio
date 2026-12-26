"""
Streamlit Price & Promotion (P&P) Modeling App
Upload a Nielsen/Circana-style weekly POS export, fit a sign-constrained
log-log marketing-mix model with cross-validated regularization, explore
decomposition and a what-if scenario simulator, and download a full PDF
insights & recommendations report.
"""
import io
import os

import altair as alt
import pandas as pd
import streamlit as st

from mmm_core import (
    parse_pos_file, engineer_features, data_diagnostics, fit_model,
    volume_decomposition, due_to_waterfall, simulate_scenario, DataFormatError,
)
from insights import generate_insights, generate_recommendations, generate_caveats
from pdf_report import build_pdf

st.set_page_config(page_title="P&P Model Studio", page_icon="📈", layout="wide")

SAMPLE_XLSX = os.path.join(os.path.dirname(__file__), "sample_data", "sample_pos_data.xlsx")
SAMPLE_CSV = os.path.join(os.path.dirname(__file__), "sample_data", "sample_pos_data.csv")


def _init_state():
    for key, default in [("fit_result", None), ("df_features", None), ("diagnostics", None),
                          ("brand_label", "Uploaded Brand"), ("scenario_table", None),
                          ("inert_levers", []), ("scenario_inputs", None)]:
        if key not in st.session_state:
            st.session_state[key] = default


_init_state()

# ----------------------------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------------------------
st.sidebar.title("📈 P&P Model Studio")
st.sidebar.caption("Price & Promotion modeling — load data, fit, simulate, export.")

st.sidebar.header("1. Data")
with st.sidebar.expander("Need a template? Download sample data", expanded=False):
    c1, c2 = st.columns(2)
    if os.path.exists(SAMPLE_XLSX):
        with open(SAMPLE_XLSX, "rb") as f:
            c1.download_button("Sample .xlsx", f, file_name="sample_pos_data.xlsx")
    if os.path.exists(SAMPLE_CSV):
        with open(SAMPLE_CSV, "rb") as f:
            c2.download_button("Sample .csv", f, file_name="sample_pos_data.csv")

uploaded = st.sidebar.file_uploader("Upload your POS export (.xlsx, .xls, .csv)", type=["xlsx", "xls", "csv"])
use_sample = st.sidebar.button("Or load the bundled sample data", use_container_width=True)
brand_label = st.sidebar.text_input("Label for this dataset (shown in the report)", value=st.session_state["brand_label"])
st.session_state["brand_label"] = brand_label

st.sidebar.header("2. Model Settings")
alpha_mode = st.sidebar.radio("Regularization (ridge alpha)", ["Auto (cross-validated)", "Manual"], index=0)
manual_alpha = None
if alpha_mode == "Manual":
    manual_alpha = st.sidebar.slider("Alpha", 0.0, 5.0, 0.05, step=0.01)
min_train_weeks = st.sidebar.slider("Minimum training weeks for CV folds", 26, 104, 52, step=2)

st.sidebar.header("3. Scenario Simulator Inputs")
with st.sidebar.form("scenario_form"):
    st.caption("These drive the forward-looking what-if simulation and the PDF report's scenario section.")
    base_price_chg_pct = st.slider("Base price change (%)", -20.0, 20.0, 5.0, step=0.5) / 100
    comp_price_chg_pct = st.slider("Competitor price change (%)", -20.0, 20.0, 2.0, step=0.5) / 100
    acv_chg_pct = st.slider("ACV distribution change (%)", -30.0, 30.0, -5.0, step=0.5) / 100
    sku_chg_pct = st.slider("SKU / assortment change (%)", -30.0, 30.0, 10.0, step=0.5) / 100
    category_trend_pct = st.slider("Macro category trend (%/yr)", -15.0, 15.0, -1.3, step=0.1) / 100
    planned_discount_pct = st.slider("Planned avg. promo discount depth (%)", 0.0, 60.0, 23.0, step=0.5) / 100
    planned_tpr_bww = st.number_input("Planned annual TPR-only Base-Weighted Weeks", 0.0, 52.0, 9.0, step=0.5)
    planned_feat_bww = st.number_input("Planned annual Feature-only Base-Weighted Weeks", 0.0, 52.0, 8.0, step=0.5)
    planned_disp_any_bww = st.number_input("Planned annual Display/F&D Base-Weighted Weeks", 0.0, 52.0, 2.0, step=0.5)
    weeks_per_period = st.number_input("Weeks per simulated period", 13, 104, 52, step=1)
    run_scenario = st.form_submit_button("Run / update scenario", use_container_width=True)

# ----------------------------------------------------------------------------
# DATA LOAD
# ----------------------------------------------------------------------------
st.title("Price & Promotion (P&P) Model Studio")
st.caption("Upload weekly syndicated POS data, fit an elasticity model, explore decomposition, "
           "simulate next year, and export a PDF report with insights and recommendations.")

file_to_parse = None
file_name = None
if uploaded is not None:
    file_to_parse, file_name = uploaded, uploaded.name
elif use_sample:
    file_to_parse, file_name = open(SAMPLE_XLSX, "rb"), "sample_pos_data.xlsx"

# Parse only when the data source changes, not on every rerun.
data_id = None
if file_to_parse is not None:
    data_id = (file_name, uploaded.size) if uploaded is not None else "sample"

if file_to_parse is not None and (use_sample or data_id != st.session_state.get("data_id")):
    try:
        raw_df = parse_pos_file(file_to_parse, file_name)
        df = engineer_features(raw_df)
        diagnostics = data_diagnostics(df)
        st.session_state["df_features"] = df
        st.session_state["diagnostics"] = diagnostics
        st.session_state["fit_result"] = None  # force refit on new data
        st.session_state["data_id"] = data_id
        st.session_state.pop("waterfall", None)  # drop results from the old data
        st.success(f"Parsed {len(df)} weeks of data ({df['week'].min().date()} → {df['week'].max().date()}).")
    except DataFormatError as e:
        st.error(f"Could not parse this file: {e}")
    except Exception as e:
        st.error(f"Unexpected error while parsing the file: {e}")

if st.session_state["df_features"] is None:
    st.info("👈 Upload a file or click **'load the bundled sample data'** in the sidebar to get started.")
    st.stop()

df = st.session_state["df_features"]
diagnostics = st.session_state["diagnostics"]

# ----------------------------------------------------------------------------
# FIT MODEL
# ----------------------------------------------------------------------------
refit = st.sidebar.button("Refit model", use_container_width=True)  # always render it
if refit or st.session_state["fit_result"] is None:
    with st.spinner("Fitting model..."):
        st.session_state["fit_result"] = fit_model(df, alpha=manual_alpha, min_train_weeks=min_train_weeks)

fit_result = st.session_state["fit_result"]

tabs = st.tabs(["📋 Data Diagnostics", "📊 Model Fit", "🧩 Decomposition", "🔮 Scenario Simulator",
                "💡 Insights & Recommendations", "📄 PDF Report"])

# --- Tab 1: Data Diagnostics ---
with tabs[0]:
    st.subheader("Is every driver actually identifiable from this file?")
    c1, c2, c3 = st.columns(3)
    c1.metric("Weeks of history", diagnostics["n_weeks"])
    c2.metric("ACV range", f"{diagnostics['acv_range'][0]:.0f} – {diagnostics['acv_range'][1]:.0f}")
    c3.metric("Comp-price / trend corr.", f"{diagnostics['comp_trend_corr']:.2f}")
    if diagnostics["acv_flat"]:
        st.warning("ACV barely moves across the uploaded history — a distribution elasticity cannot be "
                   "reliably estimated and will be held at zero rather than guessed.")
    if diagnostics["comp_confounded"]:
        st.warning("Competitor price is strongly aligned with the overall time trend — a cross-price "
                   "elasticity cannot be reliably separated from generic market drift.")
    if diagnostics["short_history"]:
        st.warning(f"Only {diagnostics['n_weeks']} weeks were supplied; 104+ weeks (2 full years) is recommended.")
    st.dataframe(df.head(20), use_container_width=True)

# --- Tab 2: Model Fit ---
with tabs[1]:
    c1, c2, c3 = st.columns(3)
    c1.metric("In-sample R²", f"{fit_result['r2']:.3f}")
    c2.metric("In-sample MAPE", f"{fit_result['mape']:.2f}%")
    c3.metric("CV out-of-sample MAPE", f"{fit_result['oos_mape']:.2f}%" if fit_result["oos_mape"] else "n/a (manual alpha)")
    st.caption(f"Ridge alpha used: {fit_result['alpha']:.3g}")

    st.line_chart(fit_result["df"].set_index("week")[["eq_vol", "pred_eq_vol"]])

    st.subheader("Estimated coefficients")
    st.dataframe(fit_result["coefs"].rename("value").to_frame(), use_container_width=True)

    if fit_result["cv_table"] is not None:
        st.subheader("Cross-validation: alpha sweep")
        st.bar_chart(fit_result["cv_table"].set_index("alpha")["oos_mape"])

# --- Tab 3: Decomposition ---
with tabs[2]:
    df_pred, summary = volume_decomposition(fit_result)
    st.subheader("Base vs. promotion incremental volume, by year")
    st.dataframe(summary.round(2), use_container_width=True)
    stack = (summary[["MMM_Base_EQ", "MMM_Promo_Incr_EQ"]]
             .rename(columns={"MMM_Base_EQ": "Base", "MMM_Promo_Incr_EQ": "Promo incremental"})
             .reset_index().melt(id_vars="year", var_name="Component", value_name="EQ volume"))
    stack["order"] = (stack["Component"] != "Base").astype(int)  # 0 = Base, drawn at the bottom
    st.altair_chart(alt.Chart(stack).mark_bar().encode(
        x=alt.X("year:O", title="Year"),
        y=alt.Y("EQ volume:Q", stack="zero"),
        color=alt.Color("Component:N", scale=alt.Scale(domain=["Base", "Promo incremental"],
                                                       range=["#1f3864", "#f28e2b"])),
        order=alt.Order("order:Q"),
        tooltip=["year:O", "Component:N", alt.Tooltip("EQ volume:Q", format=",.0f")],
    ), use_container_width=True)

    years = sorted(df_pred["week"].dt.year.unique().tolist())
    if len(years) >= 2:
        col1, col2 = st.columns(2)
        year_from = col1.selectbox("From year", years, index=0)
        year_to = col2.selectbox("To year", years, index=len(years) - 1)
        if year_from != year_to:
            due_to, total_from, total_to, total_diff = due_to_waterfall(
                df_pred, fit_result["X_df"], fit_result["coefs"], year_from, year_to
            )
            st.subheader(f"Due-to waterfall: {year_from} → {year_to}")
            st.dataframe(due_to.rename("Volume impact").to_frame(), use_container_width=True)
            st.bar_chart(due_to.drop("Unexplained / Residual", errors="ignore"))
            st.session_state["waterfall"] = (due_to, total_from, total_to, total_diff, year_from, year_to)
    else:
        st.info("Need at least two calendar years in the data to show a year-over-year bridge.")

# --- Tab 4: Scenario ---
with tabs[3]:
    scenario_inputs = dict(
        base_price_chg_pct=base_price_chg_pct, comp_price_chg_pct=comp_price_chg_pct,
        acv_chg_pct=acv_chg_pct, sku_chg_pct=sku_chg_pct, category_trend_pct=category_trend_pct,
        planned_discount_pct=planned_discount_pct, planned_tpr_bww=planned_tpr_bww,
        planned_feat_bww=planned_feat_bww, planned_disp_any_bww=planned_disp_any_bww,
        weeks_per_period=int(weeks_per_period),
    )
    table, inert = simulate_scenario(fit_result, **scenario_inputs)
    st.session_state["scenario_table"] = table
    st.session_state["inert_levers"] = inert
    st.session_state["scenario_inputs"] = scenario_inputs

    if inert:
        st.error("These inputs have ZERO effect on the simulation because they can't be reliably "
                  "estimated from the uploaded data: " + ", ".join(inert))
    st.dataframe(table.round(2), use_container_width=True)
    st.bar_chart(table[["Baseline Period", "Simulated Period"]].loc[["Base EQ Volume", "Promo Incremental EQ Volume"]])
    st.caption(f"Expected real-world error band: ± {fit_result['oos_mape']:.0f}% MAPE (from cross-validation). "
               f"Treat these numbers as a range, not a precise forecast." if fit_result["oos_mape"] else "")

# --- Tab 5: Insights & Recommendations ---
with tabs[4]:
    if "waterfall" in st.session_state:
        due_to, total_from, total_to, total_diff, year_from, year_to = st.session_state["waterfall"]
        insights_list = generate_insights(fit_result, diagnostics, due_to, total_from, total_to)
        recs_list = generate_recommendations(fit_result, diagnostics, due_to, total_from)
        caveats_list = generate_caveats(fit_result, diagnostics)

        st.subheader("Key Insights")
        for i in insights_list:
            st.markdown(f"- {i}")
        st.subheader("Recommendations")
        for r in recs_list:
            st.markdown(f"- {r}")
        st.subheader("Caveats & Assumptions")
        for cv in caveats_list:
            st.markdown(f"- {cv}")
    else:
        st.info("Visit the Decomposition tab first and pick two years to generate insights.")

# --- Tab 6: PDF Report ---
with tabs[5]:
    st.write("Generate a shareable PDF with model fit, decomposition, scenario, insights, "
             "recommendations, and caveats.")
    if "waterfall" not in st.session_state:
        st.info("Select two years on the Decomposition tab first.")
    else:
        if st.button("Generate PDF report", type="primary"):
            due_to, total_from, total_to, total_diff, year_from, year_to = st.session_state["waterfall"]
            df_pred, summary = volume_decomposition(fit_result)
            insights_list = generate_insights(fit_result, diagnostics, due_to, total_from, total_to)
            recs_list = generate_recommendations(fit_result, diagnostics, due_to, total_from)
            caveats_list = generate_caveats(fit_result, diagnostics)
            pdf_bytes = build_pdf(
                brand_label=brand_label,
                diagnostics=diagnostics,
                fit_result=fit_result,
                decomposition_summary=summary.round(2),
                waterfall=(due_to, total_from, total_to, total_diff),
                scenario_table=st.session_state.get("scenario_table"),
                inert_levers=st.session_state.get("inert_levers", []),
                insights=insights_list,
                recommendations=recs_list,
                caveats=caveats_list,
                year_from=year_from, year_to=year_to,
                scenario_inputs=st.session_state.get("scenario_inputs"),
            )
            st.download_button("⬇️ Download PDF report", data=pdf_bytes,
                                file_name=f"{brand_label.replace(' ', '_')}_PnP_report.pdf",
                                mime="application/pdf", type="primary")
