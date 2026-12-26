"""
Mortgage Default Risk — A Data Storytelling Dashboard
=====================================================
Research: Predicting Mortgage Loan Default Risk Using Machine Learning and
Data Storytelling (Logistic Regression vs Random Forest vs XGBoost)

Run locally:  streamlit run app.py
"""
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import importlib

st.set_page_config(page_title="Mortgage Default Risk — Data Story",
                   page_icon="🏦", layout="wide")

try:
    px = importlib.import_module("plotly.express")
    go = importlib.import_module("plotly.graph_objs")
except ModuleNotFoundError as exc:
    if exc.name and exc.name.startswith("plotly"):
        st.error("Plotly is required to run this dashboard. Install it with `pip install plotly`.")
        st.stop()
    raise

NAVY = "#003E8E"
RED = "#C0392B"
GREY = "#7F8C8D"

# ---------------------------------------------------------------- paths
# All paths are anchored to the folder containing app.py, so the app works
# no matter which directory you launch `streamlit run` from.
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

# Models were saved to `models_final/`; fall back to `models/` if that is
# where they live on another machine.
MODEL_DIR = BASE_DIR / "models_final"
if not MODEL_DIR.exists() and (BASE_DIR / "models").exists():
    MODEL_DIR = BASE_DIR / "models"

REQUIRED_FILES = [
    DATA_DIR / "dashboard_test_preds.parquet",
    DATA_DIR / "dashboard_portfolio.csv",
    DATA_DIR / "eda_grouped_rates.csv",
    DATA_DIR / "exclusion_report.txt",
    RESULTS_DIR / "validation_results.csv",
    RESULTS_DIR / "test_results.csv",
    RESULTS_DIR / "capacity_analysis.csv",
    RESULTS_DIR / "calibration_by_decile.csv",
    RESULTS_DIR / "shap_importance_xgb.csv",
    RESULTS_DIR / "lr_coefficients.csv",
    RESULTS_DIR / "example_loans.csv",
    MODEL_DIR / "lr_C0.01_cwNone.joblib",
    MODEL_DIR / "rf_d12_cwNone.joblib",
    MODEL_DIR / "xgb_lr0.03_n800_d3.joblib",
]

missing = [f for f in REQUIRED_FILES if not f.exists()]
if missing:
    st.error("Some files this dashboard needs were not found:")
    st.code("\n".join(str(f) for f in missing), language="text")
    st.info("Run `prepare_dashboard_data.py` / `train_models.py` to regenerate them, "
            "or copy the missing files into the folders shown above.")
    st.stop()

# ---------------------------------------------------------------- load data


@st.cache_data
def load_all():
    d = {}
    d["test_preds"] = pd.read_parquet(DATA_DIR / "dashboard_test_preds.parquet")
    d["portfolio"] = pd.read_csv(DATA_DIR / "dashboard_portfolio.csv")
    d["eda"] = pd.read_csv(DATA_DIR / "eda_grouped_rates.csv")
    d["validation"] = pd.read_csv(RESULTS_DIR / "validation_results.csv")
    d["test_results"] = pd.read_csv(RESULTS_DIR / "test_results.csv")
    d["capacity"] = pd.read_csv(RESULTS_DIR / "capacity_analysis.csv")
    d["calibration"] = pd.read_csv(RESULTS_DIR / "calibration_by_decile.csv")
    d["shap_imp"] = pd.read_csv(RESULTS_DIR / "shap_importance_xgb.csv", index_col=0)
    d["lr_coef"] = pd.read_csv(RESULTS_DIR / "lr_coefficients.csv", index_col=0)
    d["examples"] = pd.read_csv(RESULTS_DIR / "example_loans.csv")
    with open(DATA_DIR / "exclusion_report.txt", encoding="utf-8") as f:
        d["exclusion"] = f.read()
    return d


@st.cache_resource
def load_models():
    return {
        "Logistic Regression": joblib.load(MODEL_DIR / "lr_C0.01_cwNone.joblib"),
        "Random Forest": joblib.load(MODEL_DIR / "rf_d12_cwNone.joblib"),
        "XGBoost": joblib.load(MODEL_DIR / "xgb_lr0.03_n800_d3.joblib"),
    }


DATA = load_all()

# ---------------------------------------------------------------- sidebar
st.sidebar.title("🏦 Mortgage Default Risk")
st.sidebar.caption("A data story about 757,084 mortgages")
page = st.sidebar.radio(
    "The story, in five chapters",
    ["📖 Chapter 1 — The Portfolio",
     "🔍 Chapter 2 — Risk Patterns",
     "⚖️ Chapter 3 — Three Models",
     "💬 Chapter 4 — Why Loans Default",
     "🎯 Chapter 5 — Decisions"],
)
st.sidebar.markdown("---")
st.sidebar.caption("Upek Sanjula · D/ADC/24/0004\n\n"
                   "Freddie Mac Single-Family Loan-Level Dataset\n"
                   "Cohorts 2016Q1–2018Q1")

# ---------------------------------------------------------------- helpers


def hero(text, sub):
    st.markdown(f"## {text}")
    st.markdown(f"*{sub}*")
    st.markdown("")


def style_axis(fig):
    fig.update_layout(template="plotly_white", font=dict(family="Arial", size=13))
    return fig


# ================================================================ CH 1
if page.startswith("📖"):
    hero("Chapter 1 — The Portfolio",
         "Who are the borrowers in this story?")
    st.markdown("""
    Every data story begins with its characters. Ours are **mortgages originated in the first
    quarters of 2016, 2017 and 2018**, purchased by Freddie Mac — prime, mostly 30-year,
    fixed-rate US home loans. We follow each loan for **24 months** and ask one question:
    *did the borrower fall 90 or more days behind on payments?*
    """)
    port = DATA["portfolio"]
    tot_loans = int(port.eligible.sum())
    tot_def = int(port.defaults.sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Eligible mortgages", f"{tot_loans:,}")
    c2.metric("Defaults within 24 months", f"{tot_def:,}")
    c3.metric("Default rate", f"{tot_def / tot_loans:.2%}")
    st.markdown("""
    **Why does the story need three cohorts?** The 2016 cohort *teaches* the models, the 2017
    cohort *checks* them during tuning, and the 2018 cohort is the **final exam** — it is
    evaluated exactly once, at the end. Because 2018 came after 2016, this simulates how a
    lender would really use the model: learn from the past, predict the future.
    """)
    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(port, x="cohort", y="eligible",
                     text=[f"{d:,} defaults" for d in port.defaults],
                     labels={"eligible": "Eligible loans", "cohort": "Origination cohort"},
                     title="Cohort sizes (labels show default counts)")
        fig.update_traces(marker_color=NAVY, textposition="outside")
        st.plotly_chart(style_axis(fig), width="stretch")
    with col2:
        fig = px.bar(port, x="cohort", y=port.defaults / port.eligible,
                     labels={"x": "Origination cohort", "y": "Default rate"},
                     title="Default rate by cohort")
        fig.update_traces(marker_color=NAVY)
        st.plotly_chart(style_axis(fig), width="stretch")
    with st.expander("📋 How loans were excluded (transparency)"):
        st.code(DATA["exclusion"], language="text")

# ================================================================ CH 2
elif page.startswith("🔍"):
    hero("Chapter 2 — Risk Patterns",
         "What do risky borrowers look like *before* they default?")
    st.markdown("""
    Before building any model, we simply *looked*. The portfolio's 24-month default rate is
    **0.87%** — roughly 1 borrower in 115. The charts below show how that risk concentrates
    across the information available on **day one**, at origination.
    """)
    eda = DATA["eda"]
    options = ["Credit score", "Loan-to-value ratio (%)", "Debt-to-income ratio (%)",
               "First-time homebuyer flag", "Occupancy status", "Loan purpose",
               "Property type"]
    choice = st.selectbox("Explore risk by:", options)
    sub = eda[eda.variable == choice].sort_values("default_rate_pct", ascending=False)
    fig = px.bar(sub, x="group", y="default_rate_pct",
                 hover_data=["n_loans"], color="default_rate_pct",
                 color_continuous_scale="Blues",
                 labels={"group": choice, "default_rate_pct": "Default rate (%)"})
    fig.add_hline(y=DATA["portfolio"].defaults.sum() / DATA["portfolio"].eligible.sum() * 100,
                  line_dash="dot", annotation_text="portfolio average")
    st.plotly_chart(style_axis(fig), width="stretch")
    st.markdown("""
    **The story so far:** lower credit scores, higher loan-to-value, and higher debt burdens
    all mean higher risk — exactly as credit-risk theory predicts. Each pattern on its own is
    weak (the best single feature barely separates 5.6% risk from 0.2%), so the next chapter
    asks whether *combinations* of these signals, learned by machine learning, can sharpen
    the picture.
    """)

# ================================================================ CH 3
elif page.startswith("⚖️"):
    hero("Chapter 3 — Three Models Compared",
         "A transparent workhorse and two machine-learning ensembles")
    st.markdown("""
    Three predictors compete on the same exam: **Logistic Regression** (the interpretable
    classic), **Random Forest** (many decision trees voting), and **XGBoost** (boosted trees
    that learn from each other's mistakes). All were trained on 2016Q1 and tuned on 2017Q1.
    """)
    st.subheader("The final exam — 2018Q1 test cohort (used once)")
    tr = DATA["test_results"]
    fig = go.Figure()
    for _, r in tr.iterrows():
        fig.add_trace(go.Bar(
            x=["Avg Precision", "ROC-AUC"], y=[r.avg_precision, r.roc_auc], name=r.model,
            error_y=dict(type="data", symmetric=False,
                         array=[r.ap_hi - r.avg_precision, r.auc_hi - r.roc_auc],
                         arrayminus=[r.avg_precision - r.ap_lo, r.roc_auc - r.auc_lo])))
    fig.update_layout(barmode="group", template="plotly_white",
                      title="Out-of-time performance with 95% bootstrap confidence intervals")
    st.plotly_chart(fig, width="stretch")
    st.markdown("""
    **Plot twist:** XGBoost won the practice exam (2017), but **Logistic Regression won the
    real exam (2018)** — and the difference is statistically significant. With only ~1 default
    per 115 loans, the extra flexibility of the ensembles did not pay for itself on unseen
    data. The simple, well-regularized linear model generalized better.
    """)
    st.subheader("Are the risk scores honest probabilities?")
    cal = DATA["calibration"]
    fig = go.Figure()
    for m in cal.model.unique():
        c = cal[cal.model == m]
        fig.add_trace(go.Scatter(x=c.predicted_rate, y=c.observed_rate, name=m,
                                 mode="lines+markers"))
    fig.add_trace(go.Scatter(x=[0, 0.06], y=[0, 0.06], name="perfect calibration",
                             line=dict(dash="dot", color="grey")))
    fig.update_layout(template="plotly_white", xaxis_title="Predicted default probability",
                      yaxis_title="Observed default rate",
                      title="Calibration by prediction decile (2018Q1 test)")
    st.plotly_chart(fig, width="stretch")
    st.markdown("""
    **XGBoost produces the best-calibrated probabilities** — when it says 3%, about 3% of
    those loans actually default. A lender using scores to price risk cares about this as
    much as ranking.
    """)

# ================================================================ CH 4
elif page.startswith("💬"):
    hero("Chapter 4 — Why Loans Default",
         "Opening the black box")
    st.markdown("""
    A risk score nobody can explain cannot be trusted or audited. Two complementary views:
    **SHAP values** (XGBoost) and **odds ratios** (Logistic Regression).
    """)
    col1, col2 = st.columns(2)
    with col1:
        imp = DATA["shap_imp"].head(12)
        fig = px.bar(imp.iloc[::-1], x=imp.columns[0],
                     y=[f.replace("num__", "").replace("cat__", "")
                        .replace("_", " ") for f in imp.index[::-1]],
                     orientation="h",
                     title="XGBoost — global feature importance (SHAP)")
        fig.update_layout(xaxis_title="Mean |SHAP| value", yaxis_title=None)
        fig.update_traces(marker_color=NAVY)
        st.plotly_chart(style_axis(fig), width="stretch")
    with col2:
        coef = DATA["lr_coef"].iloc[:, 0]
        odds = np.exp(coef)
        top = pd.concat([odds.sort_values(ascending=False).head(6),
                         odds.sort_values().head(3)])
        fig = px.bar(x=top.values,
                     y=[f.replace("num__", "").replace("cat__", "")
                        .replace("_", " ") for f in top.index],
                     orientation="h",
                     labels={"x": "Odds ratio (per SD increase)", "y": ""},
                     title="Logistic Regression — odds ratios")
        fig.add_vline(x=1.0, line_dash="dot", line_color="grey")
        st.plotly_chart(style_axis(fig), width="stretch")
    st.markdown("""
    **Both models agree on the story:** credit score is the strongest protective factor, while
    higher interest rate, debt-to-income and loan-to-value raise risk — the same signals a
    loan officer would name. The models learned economically sensible rules.
    """)
    st.subheader("Three example loans from the test set")
    ex = DATA["examples"]
    st.dataframe(ex.rename(columns={
        "predicted_prob": "Predicted risk", "actual": "Actually defaulted",
        "credit_score": "Credit score", "ltv": "LTV", "dti": "DTI"}),
        width="stretch")
    st.markdown("""
    The **missed default** (an actual default the model scored low) and the **false alarm**
    (a high score that never defaulted) remind us that no model is right about every borrower —
    decisions need to keep a human in the loop.
    """)

# ================================================================ CH 5
else:
    hero("Chapter 5 — Decisions & Trade-offs",
         "From risk scores to review lists")
    st.markdown("""
    For a lender, a model is not an abstract score — it is a **review budget**. Analysts can
    only inspect a fraction of loans each month. The question becomes: *if we review the
    top-risk X% of loans, how many future defaults do we catch?*
    """)
    tp = DATA["test_preds"]
    slider_col, _ = st.columns([2, 3])
    with slider_col:
        share = st.slider("Share of loans reviewed", 1, 50, 10) / 100
    k = int(len(tp) * share)
    rows = []
    for m in ["Logistic Regression", "Random Forest", "XGBoost"]:
        p = tp[f"p_{m}"]
        order = np.argsort(-p.values)
        topk = order[:k]
        caught = tp.actual_default.iloc[topk].sum()
        rows.append(dict(model=m, reviewed=k, defaults_caught=int(caught),
                         recall=caught / tp.actual_default.sum(),
                         precision=caught / k))
    res = pd.DataFrame(rows).rename(columns={
        "model": "Model", "reviewed": "Loans reviewed", "defaults_caught": "Defaults found",
        "recall": "Recall", "precision": "Precision"})
    fig = px.bar(res, x="Model", y="Defaults found",
                 hover_data=["Loans reviewed", "Recall", "Precision"],
                 color="Model", color_discrete_sequence=[NAVY, "#2E86C1", RED],
                 title=f"Reviewing the riskiest {share:.0%} of loans")
    st.plotly_chart(style_axis(fig), width="stretch")
    st.markdown("**Results at this review level**")
    st.dataframe(res.round(3), width="stretch", hide_index=True)
    st.markdown(f"""
    **The punchline:** reviewing just **{share:.0%}** of the portfolio — the loans the model
    flags as riskiest — captures roughly **{res['Defaults found'].max() / tp.actual_default.sum():.0%}**
    of all future defaults, a **{res['Recall'].max() / share:.1f}× lift** over reviewing loans at
    random. The three models are close here, which is the most practical finding of the study:
    operationally they deliver similar value, so the choice between them can rest on
    **transparency and calibration**, where Logistic Regression and XGBoost each lead.
    """)
    st.subheader("🔬 Try it yourself — score a hypothetical loan")
    models = load_models()
    c1, c2, c3 = st.columns(3)
    with c1:
        cs = st.slider("Credit score", 300, 850, 720)
        ltv = st.slider("Loan-to-value (%)", 0, 105, 80)
    with c2:
        dti = st.slider("Debt-to-income (%)", 0, 60, 35)
        rate = st.slider("Interest rate (%)", 2.0, 8.0, 4.5)
    with c3:
        upb = st.number_input("Loan balance ($)", 50000, 800000, 250000, 10000)
        ftb = st.selectbox("First-time buyer?", ["N", "Y"])
    row = pd.DataFrame({
        "credit_score": [cs], "ltv": [ltv], "cltv": [ltv], "dti": [dti], "upb": [upb],
        "interest_rate": [rate], "term": [360], "num_borrowers": [2], "mi_pct": [0],
        "msa_missing": [0], "first_time_buyer": [ftb], "occupancy": ["P"],
        "channel": ["R"], "purpose": ["P"], "property_type": ["SF"], "num_units": ["1"],
    })
    preds = {m: pipe.predict_proba(row)[:, 1][0] for m, pipe in models.items()}
    st.markdown("**Predicted 24-month default risk:**")
    cols = st.columns(3)
    for col, (m, p) in zip(cols, preds.items()):
        col.metric(m, f"{p:.2%}")
    st.caption("Educational illustration from the trained research models — not a lending decision.")
