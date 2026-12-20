"""EDA: data quality, distributions, risk drivers, payment behaviour."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import utils  # noqa: E402
from geldium import config  # noqa: E402
from geldium.cleaning import data_quality_report  # noqa: E402
from geldium.fairness import wilson_interval  # noqa: E402

utils.page_setup("EDA", "📊")
st.title("📊 Exploratory data analysis")

raw, df = utils.get_raw(), utils.get_clean()
T = config.TARGET
base_rate = df[T].mean()
df = df.assign(Status=np.where(df[T] == 1, "Delinquent", "Not delinquent"))
NUM = ["Age", "Income", "Credit_Score", "Credit_Utilization", "Missed_Payments", "Loan_Balance",
       "Debt_to_Income_Ratio", "Account_Tenure", "late_months", "missed_months", "recent_3m"]
CAT = ["Employment_Status", "Credit_Card_Type", "Location", "Age_Band"]

tabs = st.tabs(["Overview", "Data quality", "Distributions", "Risk drivers", "Payment behaviour",
                "Correlations", "Signal check"])

# ---------------------------------------------------------------- overview
with tabs[0]:
    c1, c2, c3 = st.columns(3)
    c1.metric("Customers", len(df))
    c2.metric("Delinquent", int(df[T].sum()), utils.pct(base_rate))
    c3.metric("'Flag nobody' accuracy", utils.pct(1 - base_rate),
              help="Why accuracy alone is misleading on imbalanced data")
    st.markdown("The dataset is **imbalanced**: predicting 'not delinquent' for everyone is already "
                f"{utils.pct(1 - base_rate)} accurate, so recall, precision, F1 and AUC matter more than accuracy.")
    st.dataframe(df[NUM].describe().T.round(3))

# ---------------------------------------------------------------- data quality
with tabs[1]:
    st.dataframe(data_quality_report(raw), hide_index=True)
    miss = raw.isna().sum()
    miss = miss[miss > 0].rename("missing").rename_axis("column").reset_index()
    st.plotly_chart(px.bar(miss, x="column", y="missing", title="Missing values by column",
                           color_discrete_sequence=[utils.COLORS["accent"]], text="missing"))
    st.markdown("**Is missingness related to delinquency?** (checks MCAR vs MAR/MNAR - small groups, read with care)")
    rows = []
    for col in config.NULLABLE_COLUMNS:
        isna = raw[col].isna()
        rows.append({"column": col, "n_missing": int(isna.sum()),
                     "delinquency_rate_if_missing": raw.loc[isna, T].mean(),
                     "delinquency_rate_if_present": raw.loc[~isna, T].mean()})
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True)
    st.caption("Imputation: median for numerics (robust to outliers), fitted on training data only, "
               "plus a 'was missing' flag so the model can learn from the gap itself.")

# ---------------------------------------------------------------- distributions
with tabs[2]:
    col = st.selectbox("Numeric variable", NUM, index=NUM.index("Credit_Utilization"))
    a, b = st.columns(2)
    a.plotly_chart(px.histogram(df, x=col, color="Status", barmode="overlay", opacity=0.7, nbins=30,
                                color_discrete_map={"Delinquent": utils.COLORS["delinquent"],
                                                    "Not delinquent": utils.COLORS["ok"]},
                                title=f"{col} by delinquency status"))
    b.plotly_chart(px.box(df, x="Status", y=col, color="Status", points="outliers",
                          color_discrete_map={"Delinquent": utils.COLORS["delinquent"],
                                              "Not delinquent": utils.COLORS["ok"]},
                          title=f"{col}: box plot"))

# ---------------------------------------------------------------- risk drivers
with tabs[3]:
    feat = st.selectbox("Feature", NUM + CAT, index=NUM.index("Missed_Payments"))
    d = df[[feat, T]].dropna().copy()
    if feat in CAT:
        d["bucket"] = d[feat].astype(str)
    elif d[feat].nunique() <= 8:
        d["bucket"] = d[feat].astype(int).astype(str) if float(d[feat].iloc[0]).is_integer() else d[feat].astype(str)
    else:
        d["bucket"] = pd.qcut(d[feat], q=5, duplicates="drop").astype(str)
    g = d.groupby("bucket", sort=False).agg(rate=(T, "mean"), n=(T, "size"), k=(T, "sum")).reset_index()
    if feat not in CAT:
        order = d.groupby("bucket")[feat].min().sort_values().index.tolist()
        g = g.set_index("bucket").loc[order].reset_index()
    ci = [wilson_interval(int(k), int(n)) for k, n in zip(g["k"], g["n"])]
    g["lo"], g["hi"] = [c[0] for c in ci], [c[1] for c in ci]
    fig = go.Figure(go.Bar(x=g["bucket"], y=g["rate"], marker_color=utils.COLORS["ok"],
                           error_y=dict(type="data", symmetric=False, array=g["hi"] - g["rate"],
                                        arrayminus=g["rate"] - g["lo"]),
                           customdata=g["n"], hovertemplate="%{x}<br>rate %{y:.1%}<br>n=%{customdata}<extra></extra>"))
    fig.add_hline(y=base_rate, line_dash="dash", line_color=utils.COLORS["delinquent"],
                  annotation_text=f"overall {utils.pct(base_rate)}")
    fig.update_layout(title=f"Delinquency rate by {feat} (95% Wilson intervals)", yaxis_tickformat=".0%",
                      yaxis_title="delinquency rate", xaxis_title=feat)
    st.plotly_chart(fig)
    st.caption("If the error bars all overlap the dashed line, the feature shows no reliable difference in this sample.")

# ---------------------------------------------------------------- payment behaviour
with tabs[4]:
    long = df.melt(value_vars=config.MONTH_COLS, var_name="Month", value_name="code")
    long["Status"] = long["code"].map(config.PAYMENT_LABELS)
    share = long.groupby(["Month", "Status"]).size().reset_index(name="n")
    share["share"] = share["n"] / share.groupby("Month")["n"].transform("sum")
    st.plotly_chart(px.bar(share, x="Month", y="share", color="Status", barmode="stack",
                           color_discrete_map={"On-time": "#2E8B57", "Late": "#E6A23C", "Missed": "#C0392B"},
                           title="Payment status mix by month"))
    pm = df.groupby("missed_months")[T].agg(["mean", "size"]).reset_index()
    st.plotly_chart(px.bar(pm, x="missed_months", y="mean", text="size",
                           title="Delinquency rate by number of missed months (label = customers)",
                           color_discrete_sequence=[utils.COLORS["ok"]]).update_layout(yaxis_tickformat=".0%"))
    st.caption("Customers who miss one payment often miss several - check whether that pattern shows up here.")

# ---------------------------------------------------------------- correlations
with tabs[5]:
    corr = df[NUM + [T]].corr()
    st.plotly_chart(px.imshow(corr.round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                              title="Correlation matrix (Pearson)", aspect="auto", height=650))

# ---------------------------------------------------------------- signal check
with tabs[6]:
    rows = []
    for c in NUM:
        s = df[c].fillna(df[c].median())
        rows.append({"feature": c, "univariate_auc": roc_auc_score(df[T], s)})
    sig = pd.DataFrame(rows).sort_values("univariate_auc")
    fig = px.bar(sig, x="univariate_auc", y="feature", orientation="h",
                 title="How well does each feature alone separate delinquent customers? (0.5 = no signal)",
                 color_discrete_sequence=[utils.COLORS["neutral"]])
    fig.add_vline(x=0.5, line_dash="dash", line_color="black")
    fig.update_xaxes(range=[0.3, 0.8])
    st.plotly_chart(fig)
    st.warning(
        f"Every feature sits within about {sig['univariate_auc'].sub(0.5).abs().max():.2f} of 0.5. "
        "In this sample no single variable clearly separates delinquent from non-delinquent customers, "
        "which is why the project relies on validation gates instead of assuming the features work."
    )
    st.dataframe(sig.round(3), hide_index=True)
