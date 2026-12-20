"""Score one customer or a CSV, with reasons and a suggested intervention."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

import utils  # noqa: E402
from geldium import config  # noqa: E402
from geldium.predict import explain_customer, score  # noqa: E402

utils.page_setup("Score Customers", "🎯")
meta = utils.ensure_artifacts()
art = utils.model_artifact()
df = utils.get_clean()

st.title("🎯 Score customers")
utils.gate_banner(meta)
if meta["gate"]["status"] != "PASS":
    st.warning("The model has not passed the validation gate. Treat every score below as a **demonstration of the "
               "workflow only** - do not use it to decide how a real customer is treated.")

tab1, tab2 = st.tabs(["Single customer", "Batch (CSV)"])

# ---------------------------------------------------------------- single customer
with tab1:
    med = df.median(numeric_only=True)
    with st.form("single"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Credit profile**")
            credit_score = st.slider("Credit score", 300, 850, int(med["Credit_Score"]))
            score_unknown = st.checkbox("Credit score unknown")
            util = st.slider("Credit utilisation (%)", 0, 110, int(med["Credit_Utilization"] * 100))
            dti = st.slider("Debt-to-income ratio (%)", 0, 100, int(med["Debt_to_Income_Ratio"] * 100))
        with c2:
            st.markdown("**Finances**")
            income = st.number_input("Annual income (USD)", 0, 1_000_000, int(med["Income"]), step=1000)
            income_unknown = st.checkbox("Income unknown")
            loan = st.number_input("Loan balance (USD)", 0, 1_000_000, int(med["Loan_Balance"]), step=1000)
            loan_unknown = st.checkbox("Loan balance unknown")
            tenure = st.number_input("Account tenure (years)", 0, 60, int(med["Account_Tenure"]))
        with c3:
            st.markdown("**Profile**")
            emp = st.selectbox("Employment status", ["Employed", "Self-employed", "Unemployed", "Retired"])
            card = st.selectbox("Card type", sorted(df["Credit_Card_Type"].dropna().unique()))
            missed = st.number_input("Missed payments (past 12 months)", 0, 12, int(med["Missed_Payments"]))
        st.markdown("**Payment history, last 6 months** (Month_1 = oldest)")
        mcols = st.columns(6)
        months = [mc.selectbox(f"Month {i + 1}", ["On-time", "Late", "Missed"], key=f"m{i}") for i, mc in enumerate(mcols)]
        go_btn = st.form_submit_button("Score this customer", type="primary")

    if go_btn:
        row = {"Missed_Payments": missed, "Credit_Utilization": util / 100, "Debt_to_Income_Ratio": dti / 100,
               "Credit_Score": np.nan if score_unknown else credit_score,
               "Income": np.nan if income_unknown else income, "Loan_Balance": np.nan if loan_unknown else loan,
               "Account_Tenure": tenure, "Employment_Status": emp, "Credit_Card_Type": card}
        row.update({f"Month_{i + 1}": m for i, m in enumerate(months)})
        one = pd.DataFrame([row])
        res = score(one, art, ratio_scale="fraction").iloc[0]
        p, tier = float(res["delinquency_probability"]), res["risk_tier"]

        a, b = st.columns([1, 1])
        with a:
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=p * 100, number={"suffix": "%"},
                title={"text": f"Model delinquency score — <b>{tier}</b>"},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": utils.TIER_COLORS[tier]},
                       "threshold": {"line": {"color": "black", "width": 3}, "value": art["threshold"] * 100}}))
            fig.update_layout(height=300, margin=dict(t=60, b=10))
            st.plotly_chart(fig)
            st.caption(f"Black line = High-risk threshold ({art['threshold']:.2f}). Probabilities are shifted upward by class "
                       "weighting, so compare against the threshold rather than reading the % literally.")
            st.info(f"**Suggested action ({tier}):** {config.INTERVENTIONS[tier]}")
        with b:
            reasons = explain_customer(one, art, ratio_scale="fraction", top_n=6).iloc[::-1]
            fig = go.Figure(go.Bar(x=reasons["contribution"], y=reasons["feature"], orientation="h",
                                   marker_color=[utils.COLORS["delinquent"] if v > 0 else utils.COLORS["ok"] for v in reasons["contribution"]]))
            fig.update_layout(title="Top reasons (log-odds vs the typical customer)", height=340, margin=dict(t=50))
            st.plotly_chart(fig)
            st.dataframe(reasons.iloc[::-1][["feature", "customer_value", "effect"]], hide_index=True)

# ---------------------------------------------------------------- batch
with tab2:
    st.markdown("Upload a CSV with these columns (Income, Loan_Balance and Credit_Score may be blank):")
    st.code(", ".join(config.REQUIRED_SCORING_COLUMNS), language=None)
    template = pd.read_csv(config.DATA_RAW_PATH)[[config.ID_COL, *config.REQUIRED_SCORING_COLUMNS]].head(5)
    st.download_button("Download a 5-row template", template.to_csv(index=False), "scoring_template.csv", "text/csv")
    up = st.file_uploader("Customers CSV", type=["csv"])
    if up is not None:
        try:
            data = pd.read_csv(up)
            out = score(data, art, with_reasons=True)
            out["suggested_action"] = out["risk_tier"].map(config.INTERVENTIONS)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not score this file: {exc}")
        else:
            counts = out["risk_tier"].value_counts().reindex(["High", "Medium", "Low"]).fillna(0).astype(int)
            c = st.columns(3)
            for col, t in zip(c, ["High", "Medium", "Low"]):
                col.metric(f"{t} risk", int(counts[t]))
            st.dataframe(out.sort_values("delinquency_probability", ascending=False), hide_index=True)
            st.download_button("Download scored customers", out.to_csv(index=False), "scored_customers.csv", "text/csv")
