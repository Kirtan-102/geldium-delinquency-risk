"""Explainability: coefficients, odds ratios, permutation importance."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

import utils  # noqa: E402

utils.page_setup("Explainability", "🔍")
meta = utils.ensure_artifacts()
st.title("🔍 Explainability")
utils.gate_banner(meta)

coefs = utils.table("coefficients")
grp = utils.table("feature_importance_grouped")
perm = utils.table("permutation_importance_test")

st.subheader("Direction of effect: does the model agree with credit-risk logic?")
EXPECTED = {"Missed_Payments": 1, "late_months": 1, "missed_months": 1, "recent_3m": 1,
            "Credit_Utilization": 1, "Debt_to_Income_Ratio": 1, "Credit_Score": -1, "Income": -1}
rows = []
for f, sign in EXPECTED.items():
    c = float(coefs.loc[coefs["encoded_feature"] == f, "coefficient"].iloc[0])
    rows.append({"feature": f, "expected": "raises risk" if sign > 0 else "lowers risk",
                 "model coefficient": round(c, 3), "observed": "raises risk" if c > 0 else "lowers risk",
                 "matches expectation": "✅" if (c > 0) == (sign > 0) else "❌"})
cmp = pd.DataFrame(rows)
st.dataframe(cmp, hide_index=True)
n_ok = (cmp["matches expectation"] == "✅").sum()
if n_ok < len(cmp):
    st.warning(f"{len(cmp) - n_ok} of {len(cmp)} key features have the opposite sign to credit-risk theory. "
               "With weak signal, coefficients mostly reflect noise - another reason the validation gate matters.")

a, b = st.columns(2)
with a:
    top = coefs.head(15).iloc[::-1]
    fig = go.Figure(go.Bar(x=top["coefficient"], y=top["encoded_feature"], orientation="h",
                           marker_color=[utils.COLORS["delinquent"] if v > 0 else utils.COLORS["ok"] for v in top["coefficient"]]))
    fig.update_layout(title="Largest coefficients (standardised; red raises risk, blue lowers it)", height=520)
    st.plotly_chart(fig)
with b:
    fig = px.bar(grp.sort_values("abs_coef"), x="abs_coef", y="feature", orientation="h",
                 title="Total |coefficient| by business feature", color_discrete_sequence=[utils.COLORS["neutral"]], height=520)
    st.plotly_chart(fig)

st.subheader("Permutation importance (test set)")
st.caption("How much AUC drops when a column is shuffled. Values near zero (or negative) mean the model does not really use it.")
fig = go.Figure(go.Bar(x=perm["feature"], y=perm["auc_drop_mean"], error_y=dict(type="data", array=perm["auc_drop_std"]),
                       marker_color=utils.COLORS["accent"]))
st.plotly_chart(fig)

st.subheader("Coefficient table")
st.dataframe(coefs.round(4), hide_index=True)
st.caption("odds_ratio = exp(coefficient) per 1 standard-deviation increase (numeric) or vs the other categories (one-hot). "
           "Per-customer reasons are on the Score Customers page.")
