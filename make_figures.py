"""Week 2 figures: PR curves, ROC curves, calibration plot, capacity curves."""
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve, average_precision_score, roc_auc_score

plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})
NAVY, RED, GREEN = "#003E8E", "#C0392B", "#1E8449"
COLORS = {"Logistic Regression": NAVY, "Random Forest": GREEN, "XGBoost": RED}

df = pd.read_parquet("data/df_2018Q1.parquet")
NUM = ["credit_score", "ltv", "cltv", "dti", "upb", "interest_rate", "term",
       "num_borrowers", "mi_pct", "msa_missing"]
CAT = ["first_time_buyer", "occupancy", "channel", "purpose", "property_type", "num_units"]
for c in NUM:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df["num_units"] = df["num_units"].astype(str)
y = df["default_24m"].astype(int).values
X = df[NUM + CAT]

MODEL_FILES = {
    "Logistic Regression": "models/lr_C0.01_cwNone.joblib",
    "Random Forest": "models/rf_d12_cwNone.joblib",
    "XGBoost": "models/xgb_lr0.03_n800_d3.joblib",
}
preds = {}
for name, path in MODEL_FILES.items():
    preds[name] = joblib.load(path).predict_proba(X)[:, 1]
names = list(MODEL_FILES)

# ---- Precision-Recall curves
fig, ax = plt.subplots(figsize=(6, 4.5))
for name in names:
    pr, rc, _ = precision_recall_curve(y, preds[name])
    ap = average_precision_score(y, preds[name])
    ax.plot(rc, pr, color=COLORS[name], label=f"{name} (AP = {ap:.4f})")
ax.axhline(y.mean(), color="grey", ls="--", lw=1, label=f"Prevalence baseline ({y.mean():.3%})")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_title("Precision–Recall curves — 2018Q1 test cohort")
ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig("figs/test_pr_curves.png"); plt.close()

# ---- ROC curves
fig, ax = plt.subplots(figsize=(6, 4.5))
for name in names:
    fpr, tpr, _ = roc_curve(y, preds[name])
    auc = roc_auc_score(y, preds[name])
    ax.plot(fpr, tpr, color=COLORS[name], label=f"{name} (AUC = {auc:.4f})")
ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=1)
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.set_title("ROC curves — 2018Q1 test cohort")
ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig("figs/test_roc_curves.png"); plt.close()

# ---- Calibration plot (deciles of predicted risk)
fig, ax = plt.subplots(figsize=(6, 4.5))
for name in names:
    p = preds[name]
    q = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
    obs = [y[(q == d).values].mean() for d in range(10)]
    predm = [p[(q == d).values].mean() for d in range(10)]
    ax.plot(predm, obs, "o-", color=COLORS[name], label=name, ms=4)
ax.plot([0, 0.05], [0, 0.05], color="grey", ls="--", lw=1, label="Perfect calibration")
ax.set_xlabel("Mean predicted default probability"); ax.set_ylabel("Observed default rate")
ax.set_title("Calibration by prediction decile — 2018Q1 test cohort")
ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig("figs/test_calibration.png"); plt.close()

# ---- Capacity curve (recall vs review share)
fig, ax = plt.subplots(figsize=(6, 4.5))
for name in names:
    p = preds[name]
    order = np.argsort(-p)
    y_sorted = y[order]
    recalls, fracs = [], []
    for frac in np.linspace(0.005, 0.5, 50):
        k = int(len(y) * frac)
        recalls.append(y_sorted[:k].sum() / y.sum())
        fracs.append(frac * 100)
    ax.plot(fracs, recalls, color=COLORS[name], label=name)
ax.set_xlabel("Share of loans reviewed (%)"); ax.set_ylabel("Share of defaults found")
ax.set_title("Review-capacity trade-off — 2018Q1 test cohort")
ax.axvline(10, color="grey", ls=":", lw=1)
ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig("figs/test_capacity.png"); plt.close()
print("figures saved")
