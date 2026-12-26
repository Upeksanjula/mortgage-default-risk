"""Week 2 — Explainability: SHAP for XGBoost, coefficients for Logistic Regression."""
import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

plt.rcParams.update({"figure.dpi": 150, "font.size": 10})
NAVY = "#003E8E"

df = pd.read_parquet("data/df_2018Q1.parquet")
NUM = ["credit_score", "ltv", "cltv", "dti", "upb", "interest_rate", "term",
       "num_borrowers", "mi_pct", "msa_missing"]
CAT = ["first_time_buyer", "occupancy", "channel", "purpose", "property_type", "num_units"]
for c in NUM:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df["num_units"] = df["num_units"].astype(str)
X = df[NUM + CAT]
y = df["default_24m"].astype(int).values

# ---------- XGBoost SHAP ----------
xgb_pipe = joblib.load("models/xgb_lr0.03_n800_d3.joblib")
Xt = xgb_pipe.named_steps["prep"].transform(X)
feat_names = list(xgb_pipe.named_steps["prep"].get_feature_names_out())
Xt_df = pd.DataFrame(Xt, columns=feat_names)

explainer = shap.TreeExplainer(xgb_pipe.named_steps["clf"])
sample = np.random.default_rng(42).choice(len(Xt_df), 20000, replace=False)
Xs = Xt_df.iloc[sample]
shap_values = explainer.shap_values(Xs)
if isinstance(shap_values, list):
    shap_values = shap_values[1]

# global summary plot
plt.figure()
shap.summary_plot(shap_values, Xs, max_display=15, show=False)
plt.title("SHAP global feature importance — XGBoost")
plt.tight_layout(); plt.savefig("figs/shap_summary_xgb.png", bbox_inches="tight"); plt.close()

# bar chart of mean |SHAP|
imp = pd.Series(np.abs(shap_values).mean(axis=0), index=feat_names).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(7, 4.5))
imp.head(15).iloc[::-1].plot(kind="barh", ax=ax, color=NAVY)
ax.set_title("XGBoost — mean |SHAP| value (top 15 features)")
ax.set_xlabel("Mean |SHAP|")
plt.tight_layout(); plt.savefig("figs/shap_importance_xgb.png"); plt.close()
imp.head(20).to_csv("results/shap_importance_xgb.csv")

# ---------- Logistic Regression coefficients ----------
lr_pipe = joblib.load("models/lr_C0.01_cwNone.joblib")
coefs = pd.Series(lr_pipe.named_steps["clf"].coef_[0], index=feat_names)
# exponentiate for odds-ratio interpretation (features are standardized)
odds = np.exp(coefs).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(7, 5))
top = pd.concat([odds.head(10), odds.tail(5)]).sort_values()
top.plot(kind="barh", ax=ax, color=NAVY)
ax.axvline(1.0, color="grey", ls="--", lw=1)
ax.set_title("Logistic Regression — odds ratios (standardized features)")
plt.tight_layout(); plt.savefig("figs/lr_odds_ratios.png"); plt.close()
coefs.sort_values(ascending=False).to_csv("results/lr_coefficients.csv")

# ---------- example loans for local explanation ----------
p = xgb_pipe.predict_proba(X)[:, 1]
order = np.argsort(-p)
tp = None; fn_mask = y == 1
for i in order:
    if y[i] == 1 and p[i] > np.percentile(p, 99):
        tp = i; break
# missed default: actual default with lowest predicted risk
fn = int(np.argmin(np.where(fn_mask, p, np.inf)))
# false alarm: highest predicted risk among non-defaults
fp = int(order[np.argmax(y[order[:1000]] == 0)] if (y[order[:1000]] == 0).any() else order[0])
examples = pd.DataFrame({
    "case": ["true_positive", "missed_default", "false_alarm"],
    "loan_index": [tp, fn, fp],
    "predicted_prob": [p[tp], p[fn], p[fp]],
    "actual": [y[tp], y[fn], y[fp]],
    "credit_score": [X.iloc[tp].credit_score, X.iloc[fn].credit_score, X.iloc[fp].credit_score],
    "ltv": [X.iloc[tp].ltv, X.iloc[fn].ltv, X.iloc[fp].ltv],
    "dti": [X.iloc[tp].dti, X.iloc[fn].dti, X.iloc[fp].dti],
})
examples.to_csv("results/example_loans.csv", index=False)
print(examples.to_string(index=False))
print("\nTop 10 XGBoost SHAP features:\n", imp.head(10))
print("\nLR top 5 risk-increasing:\n", odds.head(5))
print("\nLR top 5 risk-decreasing:\n", odds.tail(5))
