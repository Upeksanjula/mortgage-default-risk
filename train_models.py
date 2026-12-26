"""
Week 2 — Train and tune the three models.
Train: 2016Q1 | Validation (model selection): 2017Q1 | Test: untouched (2018Q1)

Leakage safety:
  - Imputation and encoding are fitted inside the pipeline (training data only)
  - The test set is never loaded here
"""
import pandas as pd
import numpy as np
import joblib
import time
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

NUM = ["credit_score", "ltv", "cltv", "dti", "upb", "interest_rate", "term",
       "num_borrowers", "mi_pct", "msa_missing"]
CAT = ["first_time_buyer", "occupancy", "channel", "purpose", "property_type", "num_units"]

def load(partition):
    df = pd.read_parquet(f"data/df_{partition}.parquet")
    df = df.copy()
    for c in NUM:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["num_units"] = df["num_units"].astype(str)
    y = df["default_24m"].astype(int).values
    return df[NUM + CAT], y

X_train, y_train = load("2016Q1")
X_val, y_val = load("2017Q1")
print(f"train {X_train.shape}, pos rate {y_train.mean():.4%}", flush=True)
print(f"val   {X_val.shape}, pos rate {y_val.mean():.4%}", flush=True)

spw = (1 - y_train.mean()) / y_train.mean()
print(f"scale_pos_weight = {spw:.1f}", flush=True)

def make_pre(scale):
    num = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    return ColumnTransformer([
        ("num", Pipeline(num), NUM),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), CAT),
    ])

results = []

def evaluate(name, pipe, fit_time):
    t0 = time.time()
    p_val = pipe.predict_proba(X_val)[:, 1]
    ap = average_precision_score(y_val, p_val)
    auc = roc_auc_score(y_val, p_val)
    brier = brier_score_loss(y_val, p_val)
    results.append(dict(model=name, avg_precision=ap, roc_auc=auc, brier=brier,
                        fit_seconds=fit_time, predict_seconds=time.time() - t0))
    joblib.dump(pipe, f"models/{name}.joblib")
    print(f"{name:<28} AP={ap:.4f}  AUC={auc:.4f}  Brier={brier:.5f}  ({fit_time:.0f}s fit)",
          flush=True)

import os; os.makedirs("models", exist_ok=True)

# --- Prevalence baseline (no learning): predict training prevalence for everyone
base_rate = y_train.mean()
ap = average_precision_score(y_val, np.full(len(y_val), base_rate))
auc = roc_auc_score(y_val, np.full(len(y_val), base_rate))
brier = brier_score_loss(y_val, np.full(len(y_val), base_rate))
results.append(dict(model="baseline_prevalence", avg_precision=ap, roc_auc=auc,
                    brier=brier, fit_seconds=0, predict_seconds=0))
print(f"{'baseline (train prevalence)':<28} AP={ap:.4f}  AUC={auc:.4f}  Brier={brier:.5f}", flush=True)

# --- Logistic Regression
for cw in [None, "balanced"]:
    for C in [0.01, 0.1, 1.0]:
        name = f"lr_C{C}_cw{cw}"
        pipe = Pipeline([("prep", make_pre(scale=True)),
                        ("clf", LogisticRegression(C=C, class_weight=cw,
                                                   max_iter=1000, n_jobs=2))])
        t0 = time.time(); pipe.fit(X_train, y_train)
        evaluate(name, pipe, time.time() - t0)

# --- Random Forest
for cw in [None, "balanced"]:
    for depth in [12, None]:
        name = f"rf_d{depth}_cw{cw}"
        pipe = Pipeline([("prep", make_pre(scale=False)),
                         ("clf", RandomForestClassifier(n_estimators=250,
                                                        max_depth=depth,
                                                        min_samples_leaf=10,
                                                        class_weight=cw,
                                                        n_jobs=2, random_state=42))])
        t0 = time.time(); pipe.fit(X_train, y_train)
        evaluate(name, pipe, time.time() - t0)

# --- XGBoost
for sp in [1.0, spw]:
    for depth in [4, 6]:
        name = f"xgb_d{depth}_spw{round(sp)}"
        pipe = Pipeline([("prep", make_pre(scale=False)),
                         ("clf", XGBClassifier(n_estimators=400, max_depth=depth,
                                               learning_rate=0.05,
                                               scale_pos_weight=sp,
                                               tree_method="hist",
                                               random_state=42, n_jobs=2,
                                               eval_metric="aucpr"))])
        t0 = time.time(); pipe.fit(X_train, y_train)
        evaluate(name, pipe, time.time() - t0)

res = pd.DataFrame(results).sort_values("avg_precision", ascending=False)
res.to_csv("results/validation_results.csv", index=False)
print("\nTop 10 by validation average precision:\n", res.head(10).to_string(index=False), flush=True)
