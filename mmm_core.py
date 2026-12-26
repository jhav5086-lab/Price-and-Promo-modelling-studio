"""
mmm_core.py
Core Price & Promotion (P&P) modeling pipeline: parsing, feature engineering,
sign-constrained regression with cross-validated regularization, volume
decomposition, and a next-period scenario simulator.

This module has NO Streamlit dependency so it can be unit-tested or reused
outside the app.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import lsq_linear

FEATURES = [
    "log_base_price", "log_comp_price", "log_acv", "log_sku",
    "promo_discount_pct", "lag_promo_discount",
    "tpr_bww", "feat_bww", "disp_any_bww",
    "trend", "sin_52", "cos_52",
]

# Index 0 is the constant; order below must match ["const"] + FEATURES
LOWER_BOUNDS = [-np.inf, -np.inf, 0.0, 0.0, 0.0, 0.0, -np.inf, 0.0, 0.0, 0.0, -np.inf, -np.inf, -np.inf]
UPPER_BOUNDS = [np.inf, 0.0, np.inf, np.inf, np.inf, np.inf, 0.0, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf]

ALPHA_GRID = [0.0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0]

REQUIRED_METRICS = {
    "eq_vol": "EQ Vol",
    "dollar_sales": "Dollar Sales",
    "acv_pct": "% ACV (Avg) Selling",
    "sku_count": "Avg No of Items",
    "nielsen_base_eq": "Eq Base Vol",
    "no_promo_base_dollar": "No Promo Base $",
    "no_promo_base_eq": "No Promo Base Eq Vol",
    "tpr_base_eq": "Eq Base Vol - TPR",
    "feat_base_eq": "Eq Base Vol - Feat Only",
    "disp_base_eq": "Eq Base Vol - Disp Only",
    "fd_base_eq": "Eq Base Vol - Feat & Disp",
    "any_promo_dollar": "Any Promo $ Vol",
    "any_promo_eq": "Any Promo Eq Vol",
}


class DataFormatError(ValueError):
    """Raised when the uploaded file doesn't match the expected POS export layout."""


def load_raw(file_like, filename: str) -> pd.DataFrame:
    """Load an uploaded .xlsx/.xls/.csv into a headerless raw DataFrame."""
    if filename.lower().endswith(".csv"):
        return pd.read_csv(file_like, header=None)
    return pd.read_excel(file_like, header=None)


def _find_block(df_raw: pd.DataFrame, label: str) -> int:
    hits = df_raw.index[df_raw[0].astype(str).str.strip() == label]
    if len(hits) == 0:
        raise DataFormatError(
            f"Could not find a '{label}' row in column A. "
            "Make sure the file follows the sample template layout "
            "(a 'Category' block and a 'Brand' block, each with the usual Nielsen/Circana metric rows)."
        )
    return hits[0]


def _extract_row(df_raw: pd.DataFrame, start_idx: int, metric_name: str, n_weeks: int) -> np.ndarray:
    block = df_raw.iloc[start_idx: start_idx + 45]
    match = block[block[1].astype(str).str.strip() == metric_name]
    if match.empty:
        raise DataFormatError(
            f"Metric row '{metric_name}' not found under the block starting at row {start_idx}."
        )
    return pd.to_numeric(match.iloc[0, 2:2 + n_weeks], errors="coerce").values


def parse_pos_file(file_like, filename: str) -> pd.DataFrame:
    """Parse a Nielsen/Circana-style POS export into a tidy weekly DataFrame.

    Expects a 'Category' block and a 'Brand' block (column A), each followed
    by metric rows in column B, with up to 104+ weekly columns starting at
    column C. Works whether or not the sheet still has the 'Hint...' / 'Geography'
    header rows above the 'Category' row.
    """
    df_raw = load_raw(file_like, filename)
    if df_raw.shape[1] < 3:
        raise DataFormatError("File does not have enough columns for a weekly POS export.")

    cat_start = _find_block(df_raw, "Category")
    brand_start = _find_block(df_raw, "Brand")

    # Infer week count from the Category header row: trailing non-null columns
    header_row = df_raw.iloc[cat_start, 2:]
    n_weeks = int(header_row.notna().sum())
    if n_weeks < 10:
        raise DataFormatError("Fewer than 10 weekly columns were detected; check the file layout.")

    weeks = pd.to_datetime(df_raw.iloc[cat_start, 2:2 + n_weeks].values, errors="coerce")
    if weeks.isna().any():
        raise DataFormatError("Some week-date headers could not be parsed as dates.")

    data = {"week": weeks}
    for col_name, metric in REQUIRED_METRICS.items():
        data[col_name] = _extract_row(df_raw, brand_start, metric, n_weeks)
    data["cat_no_promo_base_dollar"] = _extract_row(df_raw, cat_start, "No Promo Base $", n_weeks)
    data["cat_no_promo_base_eq"] = _extract_row(df_raw, cat_start, "No Promo Base Eq Vol", n_weeks)

    df = pd.DataFrame(data).sort_values("week").reset_index(drop=True)
    _validate_raw(df)
    return df


def _validate_raw(df: pd.DataFrame) -> None:
    problems = []
    if (df["eq_vol"] <= 0).any():
        problems.append("Some weeks have zero/negative EQ Vol (would break the log transform).")
    if (df["any_promo_eq"] == 0).any():
        problems.append("Some weeks have zero 'Any Promo Eq Vol' (division by zero in promo price).")
    if (df["no_promo_base_eq"] == 0).any():
        problems.append("Some weeks have zero 'No Promo Base Eq Vol' (division by zero in base price).")
    comp_eq = df["cat_no_promo_base_eq"] - df["no_promo_base_eq"]
    if (comp_eq <= 0).any():
        problems.append(
            "Category 'No Promo Base Eq Vol' is not consistently larger than the Brand's own — "
            "the derived competitor volume/price would be zero or negative for some weeks."
        )
    if problems:
        raise DataFormatError(" | ".join(problems))


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["base_price_eq"] = df["no_promo_base_dollar"] / df["no_promo_base_eq"]
    comp_dollar = df["cat_no_promo_base_dollar"] - df["no_promo_base_dollar"]
    comp_eq = df["cat_no_promo_base_eq"] - df["no_promo_base_eq"]
    df["comp_base_price_eq"] = comp_dollar / comp_eq

    df["promo_price_eq"] = df["any_promo_dollar"] / df["any_promo_eq"]
    df["promo_discount_pct"] = (1.0 - (df["promo_price_eq"] / df["base_price_eq"])).clip(lower=0)
    # Fill the first week's lag with the mean of weeks 2..N only (avoids leaking the
    # first week's own value, or any single week, back into itself).
    fill_val = df["promo_discount_pct"].iloc[1:].mean() if len(df) > 1 else df["promo_discount_pct"].mean()
    df["lag_promo_discount"] = df["promo_discount_pct"].shift(1).fillna(fill_val)

    df["tpr_bww"] = df["tpr_base_eq"] / df["nielsen_base_eq"]
    df["feat_bww"] = df["feat_base_eq"] / df["nielsen_base_eq"]
    df["disp_any_bww"] = (df["disp_base_eq"] + df["fd_base_eq"]) / df["nielsen_base_eq"]

    t = np.arange(len(df))
    df["trend"] = t / 52.0
    df["sin_52"] = np.sin(2 * np.pi * t / 52.0)
    df["cos_52"] = np.cos(2 * np.pi * t / 52.0)

    df["log_eq_vol"] = np.log(df["eq_vol"])
    df["log_base_price"] = np.log(df["base_price_eq"])
    df["log_comp_price"] = np.log(df["comp_base_price_eq"])
    df["log_acv"] = np.log(df["acv_pct"])
    df["log_sku"] = np.log(df["sku_count"])
    return df


def data_diagnostics(df: pd.DataFrame) -> dict:
    """Flags identifiability problems the user should know about before trusting elasticities."""
    out = {}
    acv_std = df["acv_pct"].std()
    out["acv_range"] = (float(df["acv_pct"].min()), float(df["acv_pct"].max()))
    out["acv_std"] = float(acv_std)
    out["acv_flat"] = bool(acv_std < 1.0)  # near-constant distribution -> unidentifiable elasticity

    corr_comp_trend = float(df["log_comp_price"].corr(pd.Series(np.arange(len(df)))))
    out["comp_trend_corr"] = corr_comp_trend
    out["comp_confounded"] = bool(abs(corr_comp_trend) > 0.75)

    out["n_weeks"] = len(df)
    out["n_years"] = df["week"].dt.year.nunique()
    out["short_history"] = bool(len(df) < 104)
    return out


def _fit(Xv: np.ndarray, yv: np.ndarray, alpha: float) -> np.ndarray:
    reg_eye = np.sqrt(alpha) * np.eye(Xv.shape[1])
    reg_eye[0, 0] = 0.0  # never penalize the intercept
    X_aug = np.vstack([Xv, reg_eye])
    y_aug = np.concatenate([yv, np.zeros(Xv.shape[1])])
    coefs = lsq_linear(X_aug, y_aug, bounds=(LOWER_BOUNDS, UPPER_BOUNDS)).x
    # A driver that never changes has no estimable effect: hold it at zero and
    # let the intercept absorb it.
    flat = np.ptp(Xv, axis=0) == 0
    flat[0] = False
    if flat.any():
        coefs = np.zeros(Xv.shape[1])
        keep = ~flat
        coefs[keep] = lsq_linear(X_aug[:, keep], y_aug, bounds=(np.asarray(LOWER_BOUNDS)[keep], np.asarray(UPPER_BOUNDS)[keep])).x
    return coefs


def _walk_forward_folds(n: int, min_train_weeks: int = 52, n_folds: int = 5):
    if n <= min_train_weeks + 5:
        return [(max(int(n * 0.7), 10), n)]
    test_span = max((n - min_train_weeks) // n_folds, 5)
    folds = []
    tr_end = min_train_weeks
    while tr_end < n:
        te_end = min(tr_end + test_span, n)
        if te_end > tr_end:
            folds.append((tr_end, te_end))
        tr_end = te_end
    return folds


def fit_model(df: pd.DataFrame, alpha: float | None = None, min_train_weeks: int = 52):
    """Fits the sign-constrained MMM. If alpha is None, selects it via walk-forward CV."""
    # has_constant="add": without it, any flat column (e.g. ACV stuck at 99) makes
    # statsmodels skip the intercept and the fit crashes.
    X_df = sm.add_constant(df[FEATURES], has_constant="add")
    y = df["log_eq_vol"].values
    n = len(df)

    cv_table = None
    if alpha is None:
        folds = _walk_forward_folds(n, min_train_weeks=min_train_weeks)
        cv_rows = []
        for a in ALPHA_GRID:
            maes = []
            for tr_end, te_end in folds:
                b = _fit(X_df.values[:tr_end], y[:tr_end], a)
                pred = np.exp(X_df.values[tr_end:te_end] @ b)
                act = df["eq_vol"].values[tr_end:te_end]
                maes.append(float(np.mean(np.abs(act - pred) / act) * 100))
            cv_rows.append({"alpha": a, "oos_mape": float(np.mean(maes))})
        cv_table = pd.DataFrame(cv_rows)
        alpha = float(cv_table.loc[cv_table["oos_mape"].idxmin(), "alpha"])

    coefs = pd.Series(_fit(X_df.values, y, alpha), index=X_df.columns)
    pred = np.exp(X_df.values @ coefs.values)
    r2 = 1 - np.sum((df["eq_vol"] - pred) ** 2) / np.sum((df["eq_vol"] - df["eq_vol"].mean()) ** 2)
    mape = float(np.mean(np.abs(df["eq_vol"] - pred) / df["eq_vol"]) * 100)
    oos_mape = float(cv_table["oos_mape"].min()) if cv_table is not None else None

    df_out = df.copy()
    df_out["pred_eq_vol"] = pred
    return {
        "X_df": X_df, "coefs": coefs, "alpha": alpha,
        "r2": float(r2), "mape": mape, "oos_mape": oos_mape,
        "cv_table": cv_table, "df": df_out,
    }


DRIVER_GROUPS = {
    "Base Price (Inflation)": ["log_base_price"],
    "Competitor Price": ["log_comp_price"],
    "Distribution & Assortment (ACV/SKUs)": ["log_acv", "log_sku"],
    "Category Trend & Seasonality": ["trend", "sin_52", "cos_52"],
    "Price Discount Depth": ["promo_discount_pct", "lag_promo_discount"],
    "TPR Support (BWW)": ["tpr_bww"],
    "Feature Support (BWW)": ["feat_bww"],
    "Display / F&D Support (BWW)": ["disp_any_bww"],
}


def volume_decomposition(fit_result: dict):
    df, X_df, coefs = fit_result["df"], fit_result["X_df"], fit_result["coefs"]
    promo_cols = ["promo_discount_pct", "lag_promo_discount", "tpr_bww", "feat_bww", "disp_any_bww"]
    X_no_promo = X_df.copy()
    X_no_promo[promo_cols] = 0.0
    df["mmm_base_eq"] = np.exp(X_no_promo.values @ coefs.values)
    df["mmm_promo_incr_eq"] = df["pred_eq_vol"] - df["mmm_base_eq"]

    df["year"] = df["week"].dt.year
    summary = df.groupby("year").agg(
        Actual_EQ=("eq_vol", "sum"), Predicted_EQ=("pred_eq_vol", "sum"),
        MMM_Base_EQ=("mmm_base_eq", "sum"), MMM_Promo_Incr_EQ=("mmm_promo_incr_eq", "sum"),
        Nielsen_Base_EQ=("nielsen_base_eq", "sum"),
    )
    summary["MMM_%_Incremental"] = (summary["MMM_Promo_Incr_EQ"] / summary["Predicted_EQ"]) * 100
    summary["Nielsen_%_Incremental"] = ((summary["Actual_EQ"] - summary["Nielsen_Base_EQ"]) / summary["Actual_EQ"]) * 100
    return df, summary


def due_to_waterfall(df: pd.DataFrame, X_df: pd.DataFrame, coefs: pd.Series, year_from: int, year_to: int):
    log_contribs = pd.DataFrame(index=df.index)
    for g, cols in DRIVER_GROUPS.items():
        log_contribs[g] = sum(X_df[c] * coefs[c] for c in cols)
    log_contribs["Unexplained / Residual"] = df["log_eq_vol"] - np.log(df["pred_eq_vol"])

    m1 = df["week"].dt.year == year_from
    m2 = df["week"].dt.year == year_to
    total_from = df.loc[m1, "eq_vol"].sum()
    total_to = df.loc[m2, "eq_vol"].sum()
    total_diff = total_to - total_from
    log_gap = df.loc[m2, "log_eq_vol"].mean() - df.loc[m1, "log_eq_vol"].mean()
    weight = total_diff / log_gap if log_gap != 0 else 0.0

    due_to = pd.Series({
        col: (log_contribs.loc[m2, col].mean() - log_contribs.loc[m1, col].mean()) * weight
        for col in log_contribs.columns
    })
    return due_to, total_from, total_to, total_diff


def simulate_scenario(
    fit_result: dict,
    base_price_chg_pct: float = 0.0,
    comp_price_chg_pct: float = 0.0,
    acv_chg_pct: float = 0.0,
    sku_chg_pct: float = 0.0,
    category_trend_pct: float = 0.0,
    planned_discount_pct: float = 0.20,
    planned_tpr_bww: float = 8.0,
    planned_feat_bww: float = 8.0,
    planned_disp_any_bww: float = 2.0,
    weeks_per_period: int = 52,
):
    df, X_df, coefs = fit_result["df"], fit_result["X_df"], fit_result["coefs"]
    n = len(df)
    start = max(n - weeks_per_period, 0)
    X_base = X_df.iloc[start:].copy().reset_index(drop=True)
    base_df = df.iloc[start:].copy().reset_index(drop=True)

    X_sim = X_base.copy()
    X_sim["log_base_price"] += np.log(1.0 + base_price_chg_pct)
    X_sim["log_comp_price"] += np.log(1.0 + comp_price_chg_pct)
    X_sim["log_acv"] += np.log(1.0 + acv_chg_pct)
    X_sim["log_sku"] += np.log(1.0 + sku_chg_pct)
    X_sim["trend"] += 1.0

    base_avg_disc = base_df["promo_discount_pct"].mean()
    disc_ratio = (planned_discount_pct / base_avg_disc) if base_avg_disc > 0 else 1.0
    X_sim["promo_discount_pct"] = (base_df["promo_discount_pct"] * disc_ratio).clip(upper=0.60)
    X_sim["lag_promo_discount"] = X_sim["promo_discount_pct"].shift(1).fillna(X_sim["promo_discount_pct"].mean())

    for col, planned in [("tpr_bww", planned_tpr_bww), ("feat_bww", planned_feat_bww), ("disp_any_bww", planned_disp_any_bww)]:
        base_sum = base_df[col].sum()
        X_sim[col] = X_sim[col] * (planned / base_sum) if base_sum > 0 else 0.0

    macro_multiplier = (1.0 + category_trend_pct) / np.exp(coefs["trend"] * 1.0)
    sim_total_eq = np.exp(X_sim.values @ coefs.values) * macro_multiplier
    X_sim_zero_promo = X_sim.copy()
    X_sim_zero_promo[["promo_discount_pct", "lag_promo_discount", "tpr_bww", "feat_bww", "disp_any_bww"]] = 0.0
    sim_base_eq = np.exp(X_sim_zero_promo.values @ coefs.values) * macro_multiplier
    sim_incr_eq = sim_total_eq - sim_base_eq

    sim_base_price = base_df["base_price_eq"] * (1.0 + base_price_chg_pct)
    sim_promo_price = sim_base_price * (1.0 - X_sim["promo_discount_pct"])
    sim_dollar_sales = (sim_base_eq * sim_base_price) + (sim_incr_eq * sim_promo_price)

    # Baseline uses the same model and pricing formula as the simulation, so that
    # "% Change" reflects only the scenario inputs (it is modelled, not actual sales).
    X_base_zero_promo = X_base.copy()
    X_base_zero_promo[["promo_discount_pct", "lag_promo_discount", "tpr_bww", "feat_bww", "disp_any_bww"]] = 0.0
    base_total = np.exp(X_base.values @ coefs.values)
    base_nopromo = np.exp(X_base_zero_promo.values @ coefs.values)
    base_incr = base_total - base_nopromo
    base_price = base_df["base_price_eq"]
    base_promo_price = base_price * (1.0 - X_base["promo_discount_pct"])

    baseline_mmm_base = base_nopromo.sum()
    baseline_mmm_incr = float(base_incr.sum())
    baseline_total_eq = base_total.sum()
    baseline_dollar = ((base_nopromo * base_price) + (base_incr * base_promo_price)).sum()

    table = pd.DataFrame({
        "Baseline Period": [baseline_mmm_base, baseline_mmm_incr, baseline_total_eq,
                            (baseline_mmm_incr / (baseline_mmm_base + baseline_mmm_incr)) * 100,
                            baseline_dollar, baseline_dollar / baseline_total_eq],
        "Simulated Period": [sim_base_eq.sum(), sim_incr_eq.sum(), sim_total_eq.sum(),
                              (sim_incr_eq.sum() / sim_total_eq.sum()) * 100,
                              sim_dollar_sales.sum(), sim_dollar_sales.sum() / sim_total_eq.sum()],
    }, index=["Base EQ Volume", "Promo Incremental EQ Volume", "Total EQ Volume",
              "% Promo Incremental", "POS Dollar Sales ($)", "Realized Avg Price / EQ ($)"])
    table["% Change"] = ((table["Simulated Period"] - table["Baseline Period"]) / table["Baseline Period"]) * 100

    inert_levers = []
    if abs(acv_chg_pct) > 1e-9 and abs(coefs["log_acv"]) < 1e-6:
        inert_levers.append("ACV distribution change")
    if abs(comp_price_chg_pct) > 1e-9 and abs(coefs["log_comp_price"]) < 1e-6:
        inert_levers.append("Competitor price change")

    return table, inert_levers
