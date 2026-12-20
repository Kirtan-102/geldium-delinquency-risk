"""Geldium Delinquency Risk - dashboard home.   Run:  streamlit run app/Home.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import streamlit as st  # noqa: E402

import utils  # noqa: E402
from geldium import config  # noqa: E402
from geldium.cleaning import data_quality_report  # noqa: E402

utils.page_setup("Home", "🏦")
meta = utils.ensure_artifacts()

st.title("🏦 Geldium Delinquency Risk")
st.caption("Predictive modelling toolkit for the Head of Collections · Tata iQ × Geldium Finance")

d, m, g = meta["data"], meta["test_metrics"], meta["gate"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers", f"{d['rows']:,}")
c2.metric("Delinquency rate", utils.pct(d["delinquency_rate"]), help="Share of customers with Delinquent_Account = 1")
c3.metric("Cross-validated AUC", f"{g['cv_auc_mean']:.2f}", help="0.5 = random guessing; the plan requires ≥ 0.70")
c4.metric("Validation gate", g["status"])

utils.gate_banner(meta)

st.subheader("What this app does")
st.markdown(
    """
This dashboard implements the **Predictive Model Plan** for Geldium's credit-card delinquency problem.

| Page | Purpose |
|---|---|
| **1 · EDA** | Data quality, missing values, distributions, risk drivers and payment behaviour |
| **2 · Model Performance** | Model comparison, ROC / PR curves, threshold explorer, calibration, validation gate |
| **3 · Fairness** | Disparate-impact, demographic-parity and equalized-odds checks by customer group |
| **4 · Explainability** | Coefficients, odds ratios and permutation importance |
| **5 · Score Customers** | Score one customer or a CSV, with reasons and a suggested intervention |
"""
)

left, right = st.columns(2)
with left:
    st.subheader("Chosen model")
    st.markdown(
        f"""
**{meta['model']['type']}**, regularisation C = {meta['model']['C']}.  
Inputs: payment history (missed payments, late / missed months, recent 3-month trend), credit utilisation,
debt-to-income, credit score, income, loan balance, tenure, employment status and card type.  
Not used for scoring: `{'`, `'.join(config.EXCLUDED_FROM_MODEL)}` (identifier, possible proxy, and held back for fairness auditing).
"""
    )
    st.markdown(
        f"**High-risk threshold:** {meta['threshold']['high']:.3f}  ·  "
        f"**Medium:** ≥ {meta['threshold']['medium']:.3f}  ·  "
        f"capped at flagging {utils.pct(meta['threshold']['max_flag_rate'], 0)} of customers"
    )
with right:
    st.subheader("Data quality at a glance")
    st.dataframe(data_quality_report(utils.get_raw()), hide_index=True)

st.info(
    "Scores are probabilities, not verdicts. Use them to offer support (reminders, payment plans), "
    "keep a human in the loop for high-impact actions, and re-validate regularly."
)
