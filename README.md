# P&P Model Studio

A Streamlit app for **Price & Promotion (P&P) / Revenue Growth Management modeling** on weekly syndicated POS data (Nielsen/Circana-style exports). Upload your data, fit a sign-constrained log-log elasticity model with cross-validated regularization, explore the volume decomposition, run a what-if scenario simulator, and export a shareable PDF with insights, recommendations, and caveats.

> ⚠️ This tool supports commercial judgment — it does not replace it. See **Caveats & Assumptions**, both in-app and in the generated PDF, before acting on any number it produces.

🔗 **Live demo**: [jhav5086-lab-bnfphufbenjjwramg7x2sj.streamlit.app](https://jhav5086-lab-bnfphufbenjjwramg7x2sj.streamlit.app/)
*(Free-tier hosting — if the app shows "This app has gone to sleep," just click to wake it up; it'll load within a few seconds.)*

---

## Features

- **Upload your own data** — `.xlsx`, `.xls`, or `.csv`, in the standard weekly Nielsen/Circana export layout (Category block + Brand block). Sample templates (both formats) are downloadable from the sidebar.
- **Automatic data validation** — catches zero/negative volumes, divide-by-zero price weeks, and inconsistent category/brand totals before they silently corrupt the model.
- **Sign-constrained log-log MMM** — own-price, competitor price, distribution (ACV), assortment (SKU count), promo discount depth (with a lagged post-promotion dip), and three mutually-exclusive merchandising mechanics (TPR-only, Feature-only, Display/Feature+Display), plus trend and 52-week seasonality.
- **Cross-validated regularization** — the ridge penalty (alpha) is chosen via walk-forward, time-series cross-validation by default, instead of being picked by hand. You can also set it manually.
- **Identifiability diagnostics** — the app detects when a driver (e.g., ACV, competitor price) has too little real variation or is too confounded with the trend to be reliably estimated, and reports it explicitly instead of silently returning zero.
- **Volume decomposition** — base vs. promotion-driven incremental volume by year, plus a year-over-year "due-to" bridge across every modeled driver.
- **Configurable scenario simulator** — set your own assumptions (price change, competitor price change, ACV change, SKU change, macro trend, planned promo calendar) in the sidebar and see the simulated next-period outcome vs. the most recent baseline period. Any lever that is not statistically identifiable from your data is flagged and treated as having zero effect, rather than silently producing a misleading number.
- **One-click PDF report** — model fit & reliability, decomposition, scenario results, auto-generated insights and recommendations, and an explicit caveats/assumptions section.

---

## Quick start (local)

```bash
git clone <this-repo-url>
cd pnp-streamlit-app
python3 -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL Streamlit prints (usually `http://localhost:8501`).

## Deploying to Streamlit Community Cloud

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), click **New app**, and point it at this repo and `app.py`.
3. No secrets or external services are required — everything runs in-process.

---

## Data format

The app expects the same layout as a standard Nielsen/Circana weekly POS export:

- Column **A**: block labels — a row containing exactly `Category`, and (below it) a row containing exactly `Brand`.
- Column **B**: metric name for each row under a block (e.g., `EQ Vol`, `Dollar Sales`, `% ACV (Avg) Selling`, `No Promo Base $`, `Eq Base Vol - TPR`, etc.)
- Columns **C onward**: one weekly column per week, with the week's end-date in the header row of each block (the `Category` row).

Two optional leading rows some exports include — a "Hint: Always Pull POS Data This Way..." row and a "Geography" row — are **not required**; the parser locates the `Category`/`Brand` rows by content, not by position, so you can leave your export as-is or strip those two rows first. `sample_data/` includes both a `.xlsx` and a `.csv` template with those two rows already removed, ready to use as a reference for your own export.

Required metric rows under the **Brand** block:
`EQ Vol`, `Dollar Sales`, `% ACV (Avg) Selling`, `Avg No of Items`, `Eq Base Vol`, `No Promo Base $`, `No Promo Base Eq Vol`, `Eq Base Vol - TPR`, `Eq Base Vol - Feat Only`, `Eq Base Vol - Disp Only`, `Eq Base Vol - Feat & Disp`, `Any Promo $ Vol`, `Any Promo Eq Vol`.

Required metric rows under the **Category** block:
`No Promo Base $`, `No Promo Base Eq Vol`.

---

## Methodology summary

1. **Feature engineering**: base price and competitor price are derived from non-promoted dollars/volume; promo discount depth from promoted vs. base price; three mutually-exclusive merchandising mechanics measured as Base-Weighted Weeks (BWW); a linear trend and 52-week sine/cosine seasonality.
2. **Model**: `log(EQ Volume) ~ const + log(base price) + log(comp price) + log(ACV) + log(SKU count) + promo discount + lag(promo discount) + TPR BWW + Feature BWW + Display BWW + trend + sin(52) + cos(52)`, fit by bound-constrained least squares (`scipy.optimize.lsq_linear`) with an L2 (ridge) penalty, where economically-expected signs are enforced as hard bounds (e.g., own-price elasticity ≤ 0).
3. **Regularization**: the ridge strength is selected by walk-forward time-series cross-validation (train on an expanding early window, test on the next unseen block, repeated across several folds), rather than fixed arbitrarily.
4. **Decomposition**: base vs. promotion-incremental volume by zeroing out promotional regressors; a year-over-year "due-to" bridge using a logarithmic-mean (LMDI-style) weighting so driver contributions sum exactly to the real volume change.
5. **Scenario simulation**: shocks the fitted model's inputs for a chosen baseline period (default: most recent 52 weeks) according to user-entered assumptions, and reports base/incremental volume and dollar sales for the simulated period vs. that baseline.

### Known limitations (always shown in-app and in the PDF)

- A driver with too little historical variation (e.g., ACV sitting at 98–99% every week) or too highly correlated with the time trend (e.g., competitor price) **cannot** be reliably estimated from a single-market, limited-history file — the app detects and reports this rather than guessing.
- All figures are from a **single-brand, single-geography** regression; cannibalization/halo with other SKUs or sub-brands isn't captured.
- In-sample fit metrics (R², MAPE) typically look better than genuine forward accuracy — rely on the cross-validated out-of-sample MAPE shown alongside them.
- The scenario simulator assumes the historical weekly seasonal/promotional shape repeats, scaled to your planned annual totals; it does not know about calendar-specific changes (e.g., a holiday moving weeks).

---

## Project structure

```
pnp-streamlit-app/
├── app.py              # Streamlit UI
├── mmm_core.py         # Parsing, feature engineering, model fit, decomposition, simulator
├── pdf_report.py        # PDF report builder (fpdf2 + matplotlib)
├── insights.py          # Auto-generated insights / recommendations / caveats text
├── requirements.txt
├── .streamlit/config.toml
├── sample_data/
│   ├── sample_pos_data.xlsx
│   └── sample_pos_data.csv
└── README.md
```

## License

MIT — see `LICENSE`.
