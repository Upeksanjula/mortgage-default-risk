"""
Week 2 — Final one-shot evaluation on the untouched 2018Q1 test cohort.
The test set is used ONCE, here. No retuning afterwards.

Selected models (by 2017Q1 validation average precision):
  LogisticRegression : lr_C0.01_cwNone
  RandomForest       : rf_d12_cwNone
  XGBoost            : xgb_lr0.03_n800_d3
"""
import pandas as pd
import numpy as np
import joblib
import json
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss,
                             precision_recall_curve, roc_curve)

MODEL_FILES = {
    "Logistic Regression": "models/lr_C0.01_cwNone.joblib",
    "Random Forest": "models/rf_d12_cwNone.joblib",
    "XGBoost": "models/xgb_lr0.03_n800_d3.joblib",
}

df = pd.read_parquet("data/df_2018Q1.parquet")
NUM = ["credit_score", "ltv", "cltv", "dti", "upb", "interest_rate", "term",
       "num_borrowers", "mi_pct", "msa_missing"]
CAT = ["first_time_buyer", "occupancy", "channel", "purpose", "property_type", "num_units"]
for c in NUM:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df["num_units"] = df["num_units"].astype(str)
X_test = df[NUM + CAT]
y_test = df["default_24m"].astype(int).values
n_pos = y_test.sum()
print(f"test: {len(y_test)} loans, {n_pos} defaults ({y_test.mean():.3%})", flush=True)

def metrics(y, p):
    return dict(
        avg_precision=average_precision_score(y, p),
        roc_auc=roc_auc_score(y, p),
        brier=brier_score_loss(y, p),
    )

def capacity(y, p, frac):
    """Precision / recall / F1 when reviewing the top `frac` highest-risk loans."""
    k = int(len(y) * frac)
    idx = np.argsort(-p)[:k]
    y_hat = np.zeros(len(y), dtype=int); y_hat[idx] = 1
    tp = ((y_hat == 1) & (y == 1)).sum()
    prec = tp / max(y_hat.sum(), 1)
    rec = tp / max(y.sum(), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return prec, rec, f1, tp, k

def ece(y, p, bins=10):
    q = np.clip((p - p.min()) / max(p.max() - p.min(), 1e-9), 0, 1)
    edges = np.quantile(q, np.linspace(0, 1, bins + 1))
    e, tot = 0.0, len(y)
    for i in range(bins):
        m = (q >= edges[i]) & (q < edges[i + 1]) if i < bins - 1 else q >= edges[i]
        if m.sum() == 0: continue
        e += m.sum() / tot * abs(y[m].mean() - p[m].mean())
    return e

rows, preds, curves = [], {}, {}
rng = np.random.default_rng(42)
N_BOOT = 300

for name, path in MODEL_FILES.items():
    pipe = joblib.load(path)
    p = pipe.predict_proba(X_test)[:, 1]
    preds[name] = p
    m = metrics(y_test, p)
    ci = {}
    for metric in ["avg_precision", "roc_auc"]:
        vals = []
        for _ in range(N_BOOT):
            idx = rng.integers(0, len(y_test), len(y_test))
            if y_test[idx].sum() == 0: continue
            vals.append(average_precision_score(y_test[idx], p[idx]) if metric == "avg_precision"
                        else roc_auc_score(y_test[idx], p[idx]))
        ci[metric] = (np.percentile(vals, 2.5), np.percentile(vals, 97.5))
    row = dict(model=name, **m,
               ap_lo=ci["avg_precision"][0], ap_hi=ci["avg_precision"][1],
               auc_lo=ci["roc_auc"][0], auc_hi=ci["roc_auc"][1],
               ece=ece(y_test, p))
    for frac in [0.05, 0.10, 0.20]:
        prec, rec, f1, tp, k = capacity(y_test, p, frac)
        row[f"rec_top{int(frac*100)}"] = rec
    rows.append(row)
    curves[name] = dict(
        pr=precision_recall_curve(y_test, p),
        roc=roc_curve(y_test, p),
    )
    print(f"{name:<20} AP={m['avg_precision']:.4f} [{ci['avg_precision'][0]:.4f},{ci['avg_precision'][1]:.4f}] "
          f"AUC={m['roc_auc']:.4f} [{ci['roc_auc'][0]:.4f},{ci['roc_auc'][1]:.4f}] "
          f"Brier={m['brier']:.5f} ECE={row['ece']:.5f}", flush=True)

# paired bootstrap differences (XGBoost vs others)
print("\nPaired bootstrap differences (row - col, avg precision):", flush=True)
names = list(MODEL_FILES)
for a in names:
    for b in names:
        if a >= b: continue
        diffs = []
        pa, pb = preds[a], preds[b]
        for _ in range(N_BOOT):
            idx = rng.integers(0, len(y_test), len(y_test))
            if y_test[idx].sum() == 0: continue
            diffs.append(average_precision_score(y_test[idx], pa[idx]) -
                         average_precision_score(y_test[idx], pb[idx]))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        print(f"  {a} vs {b}: mean {np.mean(diffs):+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]", flush=True)

res = pd.DataFrame(rows)
res.to_csv("results/test_results.csv", index=False)

# capacity table (top-10% review rule)
cap_rows = []
for name, p in preds.items():
    for frac in [0.01, 0.05, 0.10, 0.20]:
        prec, rec, f1, tp, k = capacity(y_test, p, frac)
        cap_rows.append(dict(model=name, review_share=frac, loans_reviewed=k,
                             defaults_found=tp, precision=prec, recall=rec, f1=f1))
pd.DataFrame(cap_rows).to_csv("results/capacity_analysis.csv", index=False)

# calibration by decile table
cal_rows = []
for name, p in preds.items():
    q = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
    for d in range(10):
        m = q == d
        cal_rows.append(dict(model=name, decile=d + 1, n=int(m.sum()),
                             predicted_rate=float(np.mean(p[m])), observed_rate=float(y_test[m.values].mean())))
pd.DataFrame(cal_rows).to_csv("results/calibration_by_decile.csv", index=False)
np.save("results/test_predictions.npy", np.array([preds[n] for n in names]))
json.dump(names, open("results/model_names.json", "w"))
print("\nSaved: results/test_results.csv, capacity_analysis.csv, calibration_by_decile.csv", flush=True)
