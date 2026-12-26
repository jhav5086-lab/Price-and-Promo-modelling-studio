"""
insights.py
Turns model coefficients / decomposition / diagnostics into plain-English
insights, recommendations, and caveats for the PDF report and the app UI.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def generate_insights(fit_result: dict, diagnostics: dict, due_to: pd.Series,
                       total_from: float, total_to: float) -> list[str]:
    c = fit_result["coefs"]
    out = []

    pct_chg = (total_to - total_from) / total_from * 100
    direction = "grew" if pct_chg >= 0 else "declined"
    out.append(f"Total volume {direction} {abs(pct_chg):.1f}% between the first and last full year in the data.")

    if abs(c["log_base_price"]) > 1e-6:
        out.append(
            f"Estimated own-price elasticity is {c['log_base_price']:.2f}: a 1% increase in everyday shelf price "
            f"is associated with roughly a {abs(c['log_base_price']):.2f}% decrease in volume, holding promotions constant."
        )
    if c["promo_discount_pct"] > 1e-6:
        implied_lift = (np.exp(c["promo_discount_pct"] * 0.20) - 1) * 100
        out.append(
            f"Promotional discount depth has a same-week lift coefficient of {c['promo_discount_pct']:.2f}; "
            f"a 20-point discount is associated with roughly {implied_lift:.0f}% higher volume that week."
        )
    if c["lag_promo_discount"] < -1e-6:
        out.append(
            f"A post-promotion dip is present (lag coefficient {c['lag_promo_discount']:.2f}): some of the lift from "
            "a promotion is pantry-loading that borrows volume from the following week, not pure incrementality."
        )
    biggest_mech = max(["tpr_bww", "feat_bww", "disp_any_bww"], key=lambda k: c[k])
    mech_name = {"tpr_bww": "price-only (TPR) support", "feat_bww": "feature advertising",
                 "disp_any_bww": "in-store display"}[biggest_mech]
    out.append(f"Among merchandising mechanics, {mech_name} shows the largest estimated per-week lift coefficient ({c[biggest_mech]:.2f}).")

    # Waterfall-driven insights
    top_driver = due_to.drop("Unexplained / Residual", errors="ignore").abs().idxmax()
    out.append(
        f"The single largest contributor to the year-over-year volume change is '{top_driver}' "
        f"({due_to[top_driver]:+,.0f} units, {due_to[top_driver]/total_from*100:+.1f}% of the base year)."
    )

    if diagnostics["acv_flat"]:
        out.append(
            "Distribution (ACV) barely moved over the uploaded history, so the model could not estimate a "
            "reliable distribution elasticity - this driver is excluded rather than assumed to be zero-impact."
        )
    if abs(fit_result["coefs"]["log_acv"]) < 1e-6 and not diagnostics["acv_flat"]:
        out.append("Distribution (ACV) varied over the uploaded history, but the data did not show volume rising with distribution, so its effect is held at zero. This does not mean distribution has no impact.")
    if diagnostics["comp_confounded"]:
        out.append(
            "Competitor price movements were too closely aligned with the overall time trend to separate a "
            "reliable cross-price effect from generic market drift."
        )
    if diagnostics["short_history"]:
        out.append(
            f"Only {diagnostics['n_weeks']} weeks of history were provided; elasticity estimates and the "
            "cross-validated accuracy figure should be treated as provisional until more history is available."
        )
    return out


def generate_recommendations(fit_result: dict, diagnostics: dict, due_to: pd.Series, total_from: float) -> list[str]:
    c = fit_result["coefs"]
    out = []
    if c["log_base_price"] < -0.6:
        out.append("Own-price elasticity is relatively high in magnitude - test smaller, more frequent price "
                    "moves rather than one large increase, and monitor volume response closely after any change.")
    elif abs(c["log_base_price"]) > 1e-6:
        out.append("Volume appears moderately price-inelastic - there may be room to test a measured price "
                    "increase with limited volume risk, but validate with a controlled test before rolling out broadly.")

    if c["lag_promo_discount"] < -0.05:
        out.append("A meaningful post-promotion dip was detected. When evaluating ROI on deep discounts, net the "
                    "following week's shortfall against the promoted week's lift rather than looking at gross lift alone.")

    mech_coefs = {"TPR-only": c["tpr_bww"], "Feature-only": c["feat_bww"], "Display/F&D": c["disp_any_bww"]}
    best_mech = max(mech_coefs, key=mech_coefs.get)
    worst_mech = min(mech_coefs, key=mech_coefs.get)
    out.append(f"Reallocating trade spend toward {best_mech} support (highest estimated per-week lift) and away "
               f"from {worst_mech} (lowest) is worth testing, subject to retailer cost/availability constraints.")

    if diagnostics["acv_flat"]:
        out.append("If distribution gains/losses are part of the commercial plan, benchmark the expected volume "
                    "impact from external category norms or a pilot market - this model cannot supply that number.")
    if abs(fit_result["coefs"]["log_acv"]) < 1e-6 and not diagnostics["acv_flat"]:
        out.append("Check the ACV data against the source. If it is correct, estimate the distribution effect from a pilot market or category norms - this model cannot supply that number.")
    if diagnostics["comp_confounded"]:
        out.append("To genuinely measure competitor price sensitivity, collect data across multiple markets with "
                    "independent competitive pricing movement, or run a price-gap experiment.")
    if diagnostics["short_history"] or (fit_result.get("oos_mape") and fit_result["oos_mape"] - fit_result["mape"] > 3):
        out.append("Treat forward-looking simulation outputs as a directional range (+/-the cross-validated MAPE "
                    "shown in this report), not a precise point forecast, until more history is collected.")
    return out


def generate_caveats(fit_result: dict, diagnostics: dict) -> list[str]:
    out = [
        "This model is a single-geography, single-brand marketing-mix regression; it cannot capture cannibalization "
        "or halo effects with other SKUs/sub-brands not included in the uploaded file.",
        "Coefficients are sign-constrained based on standard economic priors (e.g., own-price elasticity forced "
        "non-positive); where the raw data disagreed with a prior, that coefficient was floored/capped rather than "
        "left at its unconstrained (and possibly noisy or confounded) value.",
        f"In-sample fit (R²={fit_result['r2']:.2f}, MAPE={fit_result['mape']:.1f}%) will typically look better than "
        "true forward accuracy; rely on the cross-validated out-of-sample MAPE for planning purposes.",
        "The scenario simulator assumes the historical weekly seasonal/promotional pattern repeats, scaled to the "
        "planned annual totals entered - it does not know about planned calendar changes (e.g., a shifted holiday promotion).",
        "All incremental promoted volume in the scenario simulator is priced at a single blended 'any promotion' "
        "price; if TPR, Feature, and Display mechanics run at different discount depths in reality, dollar sales "
        "estimates will be approximate.",
    ]
    if diagnostics["acv_flat"]:
        out.append("Distribution (ACV) elasticity is NOT estimated from this data (insufficient historical "
                    "variation) and any ACV assumption entered in the scenario tool has zero effect on the output.")
    if abs(fit_result["coefs"]["log_acv"]) < 1e-6 and not diagnostics["acv_flat"]:
        out.append("Distribution (ACV) elasticity is held at zero because the data did not show a positive relationship, so any ACV assumption entered in the scenario tool has zero effect on the output.")
    if diagnostics["comp_confounded"]:
        out.append("Competitor price elasticity is NOT reliably estimated from this data (confounded with the "
                    "overall time trend) and any competitor price assumption entered has zero effect on the output.")
    if diagnostics["short_history"]:
        out.append(f"Only {diagnostics['n_weeks']} weeks of data were supplied; at least 104 weeks (2 full years) "
                    "is recommended for stable seasonal and trend estimation.")
    return out
