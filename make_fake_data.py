"""Make fake POS data with KNOWN effects, then check the model recovers them.
Run from the project folder:  python make_fake_data.py
"""
import numpy as np
import pandas as pd
from mmm_core import parse_pos_file, engineer_features, fit_model

# The answer key: change these to test other situations
TRUE = dict(log_base_price=-1.5, log_comp_price=0.5, log_acv=0.8, log_sku=0.3,
            promo_discount_pct=1.0, lag_promo_discount=-0.2, tpr_bww=0.2,
            feat_bww=0.6, disp_any_bww=0.4, trend=-0.05, sin_52=0.08, cos_52=0.04)
NOISE = 0.03          # about 3% random weekly noise. Use 0 for an exact check
N, SEED = 104, 1

rng = np.random.default_rng(SEED)
u = lambda lo, hi: rng.uniform(lo, hi, N)
t = np.arange(N)

price, comp = u(1.6, 2.4), u(1.1, 1.7)
acv, sku = u(50, 95), u(15, 30)
disc = u(0.05, 0.40)
tpr, feat, disp, fd = u(0, .30), u(0, .30), u(0, .08), u(0, .08)

x = dict(log_base_price=np.log(price), log_comp_price=np.log(comp), log_acv=np.log(acv),
         log_sku=np.log(sku), promo_discount_pct=disc,
         lag_promo_discount=np.r_[disc[1:].mean(), disc[:-1]],
         tpr_bww=tpr, feat_bww=feat, disp_any_bww=disp + fd, trend=t / 52,
         sin_52=np.sin(2 * np.pi * t / 52), cos_52=np.cos(2 * np.pi * t / 52))
eq = np.exp(11.5 + sum(TRUE[k] * x[k] for k in TRUE) + rng.normal(0, NOISE, N))

base = eq * 0.8                       # "Nielsen" base volume
promo_eq = eq * 0.4
no_promo_eq = eq - promo_eq
promo_price = price * (1 - disc)

brand = {
    "EQ Vol": eq,
    "Dollar Sales": no_promo_eq * price + promo_eq * promo_price,
    "% ACV (Avg) Selling": acv,
    "Avg No of Items": sku,
    "Eq Base Vol": base,
    "No Promo Base $": no_promo_eq * price,
    "No Promo Base Eq Vol": no_promo_eq,
    "Eq Base Vol - TPR": base * tpr,
    "Eq Base Vol - Feat Only": base * feat,
    "Eq Base Vol - Disp Only": base * disp,
    "Eq Base Vol - Feat & Disp": base * fd,
    "Any Promo $ Vol": promo_eq * promo_price,
    "Any Promo Eq Vol": promo_eq,
}
other_eq = u(400_000, 600_000)        # rest of category
category = {
    "No Promo Base $": brand["No Promo Base $"] + other_eq * comp,
    "No Promo Base Eq Vol": no_promo_eq + other_eq,
}

weeks = list(pd.date_range("2018-01-07", periods=N, freq="7D"))
rows = [["Category", "Fake Category"] + weeks]
rows += [[None, k] + list(v) for k, v in category.items()]
rows += [["Brand", "Fake Brand"] + weeks]
rows += [[None, k] + list(v) for k, v in brand.items()]
pd.DataFrame(rows).to_excel("fake_pos_data.xlsx", header=False, index=False)

df = engineer_features(parse_pos_file("fake_pos_data.xlsx", "fake_pos_data.xlsx"))
exact, auto = fit_model(df, alpha=0.0), fit_model(df)
out = pd.DataFrame({"true": pd.Series(TRUE), "alpha=0": exact["coefs"],
                    "auto": auto["coefs"]}).drop("const")
print(out.round(3).to_string())
print(f"\nauto alpha = {auto['alpha']}, out-of-sample MAPE = {auto['oos_mape']:.2f}%")
