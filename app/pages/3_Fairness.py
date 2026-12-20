"""Fairness audit by customer group."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

import utils  # noqa: E402
from geldium import config  # noqa: E402
from geldium.fairness import fairness_summary, group_audit  # noqa: E402

utils.page_setup("Fairness", "⚖️")
meta = utils.ensure_artifacts()
st.title("⚖️ Fairness audit")
st.markdown(
    "Age and Location are **not** model inputs, but outcomes are audited by them (plus employment status and card type). "
    "Predictions come from **out-of-fold** scoring of all 500 customers, so every customer is scored by a model that never saw them."
)

oof = utils.table("oof_predictions_all")
thr = st.slider("Flag threshold", 0.05, 0.95, float(round(meta["threshold"]["high"], 2)), 0.01)
attr = st.selectbox("Attribute", config.FAIRNESS_GROUPS)
audit = group_audit(oof, attr, threshold=thr)
summ = fairness_summary(audit)

c = st.columns(4)
c[0].metric("Demographic-parity gap", f"{summ['demographic_parity_diff']:.2f}", help="Max − min flag rate across groups")
c[1].metric("Equalized-odds gap (TPR)", f"{summ['tpr_gap']:.2f}", help="Max − min recall across groups")
c[2].metric("Equalized-odds gap (FPR)", f"{summ['fpr_gap']:.2f}", help="Max − min false-positive rate")
c[3].metric("Groups to review", f"{summ['groups_flagged_review']} / {len(audit)}",
            help=f"Disparate-impact ratio outside {config.DI_LOWER}–{config.DI_UPPER}")

fig = go.Figure(go.Bar(
    x=audit["group"], y=audit["flag_rate"], marker_color=utils.COLORS["ok"],
    error_y=dict(type="data", symmetric=False, array=audit["flag_rate_ci_high"] - audit["flag_rate"],
                 arrayminus=audit["flag_rate"] - audit["flag_rate_ci_low"]),
    customdata=audit[["n", "delinquent_n"]], hovertemplate="%{x}<br>flag rate %{y:.1%}<br>n=%{customdata[0]}, delinquent=%{customdata[1]}<extra></extra>"))
fig.update_layout(title=f"Share flagged as high risk, by {attr} (95% intervals)", yaxis_tickformat=".0%")
st.plotly_chart(fig)

fig = go.Figure(go.Bar(x=audit["group"], y=audit["di_ratio"],
                       marker_color=[utils.COLORS["delinquent"] if s == "REVIEW" else utils.COLORS["ok"] for s in audit["di_status"]]))
fig.add_hrect(y0=config.DI_LOWER, y1=config.DI_UPPER, fillcolor="green", opacity=0.08, line_width=0)
fig.update_layout(title="Disparate-impact ratio vs reference group (green band = acceptable 0.8–1.25)")
st.plotly_chart(fig)

show = audit[["group", "n", "delinquent_n", "observed_rate", "flag_rate", "tpr", "fpr", "precision",
              "di_ratio", "di_status", "low_sample", "reference"]].round(3)
st.dataframe(show, hide_index=True)
st.caption("Reference group = largest group. 'low_sample' = fewer than "
           f"{config.MIN_POSITIVES_PER_GROUP} delinquent customers, so rates are unreliable - do not over-read small gaps.")

st.subheader("Full summary")
st.dataframe(utils.table("fairness_summary").round(3), hide_index=True)

with st.expander("Mitigation options (from the Model Plan)"):
    st.markdown(
        """
- **Before training:** rebalance or reweight under-represented groups; gather representative data.
- **During training:** drop proxy features (Location is already excluded), use regularisation or fairness constraints.
- **After training:** review thresholds and borderline cases with Compliance. Group-specific thresholds need legal sign-off.
- **Always:** formal statistical tests plus human oversight. GenAI can scaffold the analysis but is not an authority on bias.
"""
    )
