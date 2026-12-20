"""Model performance: comparison, curves, threshold explorer, calibration, validation gate."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

import utils  # noqa: E402
from geldium import config  # noqa: E402
from geldium.evaluation import classification_metrics  # noqa: E402

utils.page_setup("Model Performance", "📈")
meta = utils.ensure_artifacts()
st.title("📈 Model performance")
utils.gate_banner(meta)

tm, ci = meta["test_metrics"], meta["test_ci"]
st.subheader("Hold-out test set (100 customers, never used for training or threshold choice)")
cols = st.columns(5)
for col, (label, key) in zip(cols, [("AUC-ROC", "roc_auc"), ("Recall", "recall"), ("Precision", "precision"),
                                    ("F1", "f1"), ("PR-AUC", "pr_auc")]):
    lo, hi = ci[key]
    col.metric(label, f"{tm[key]:.2f}", help=f"95% bootstrap interval: {lo:.2f} to {hi:.2f}")
    col.caption(f"95% CI {lo:.2f} – {hi:.2f}")
st.caption(f"Base rate {utils.pct(tm['base_rate'])} · precision lift {tm['lift']:.2f}× · "
           f"accuracy {utils.pct(tm['accuracy'])} (secondary: 'flag nobody' scores {utils.pct(1 - tm['base_rate'])}) · "
           f"only {tm['n_positive']} delinquent customers in the test set, so intervals are wide.")

tabs = st.tabs(["Model comparison", "ROC & PR curves", "Threshold explorer", "Calibration", "Baselines & tuning"])

with tabs[0]:
    comp = utils.table("model_comparison")
    fig = go.Figure(go.Bar(x=comp["label"], y=comp["cv_auc_mean"], error_y=dict(type="data", array=comp["cv_auc_std"]),
                           marker_color=utils.COLORS["ok"], text=comp["cv_auc_mean"].round(2)))
    fig.add_hline(y=0.5, line_dash="dash", annotation_text="random = 0.5")
    fig.add_hline(y=config.AUC_GATE_PASS, line_dash="dot", line_color="green", annotation_text="plan target 0.70")
    fig.update_layout(title="5-fold cross-validated AUC (training data)", yaxis_range=[0.3, 0.85])
    st.plotly_chart(fig)
    st.dataframe(comp.drop(columns="model").round(3), hide_index=True)
    st.caption("A large train-vs-validation gap ('auc_gap') signals overfitting - typical for flexible models on 400 rows.")

oof = utils.table("oof_predictions_all")
test = utils.table("test_predictions")
with tabs[1]:
    a, b = st.columns(2)
    fig = go.Figure()
    for name, d in [("Out-of-fold, all 500", oof.rename(columns={"p_oof": "p"})), ("Test set, 100", test)]:
        fpr, tpr, _ = roc_curve(d["y_true"], d["p"])
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=name))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"), name="random"))
    fig.update_layout(title="ROC curve", xaxis_title="False-positive rate", yaxis_title="True-positive rate")
    a.plotly_chart(fig)
    fig = go.Figure()
    for name, d in [("Out-of-fold, all 500", oof.rename(columns={"p_oof": "p"})), ("Test set, 100", test)]:
        pr, rc, _ = precision_recall_curve(d["y_true"], d["p"])
        fig.add_trace(go.Scatter(x=rc, y=pr, mode="lines", name=name))
    fig.add_hline(y=meta["data"]["delinquency_rate"], line_dash="dash", annotation_text="base rate")
    fig.update_layout(title="Precision-recall curve", xaxis_title="Recall", yaxis_title="Precision")
    b.plotly_chart(fig)
    st.caption("A curve hugging the diagonal (ROC) or the base-rate line (PR) means the model has no usable skill.")

with tabs[2]:
    thr = st.slider("Decision threshold (probability at which a customer is flagged)", 0.05, 0.95,
                    float(round(meta["threshold"]["high"], 2)), 0.01)
    y, p = oof["y_true"].to_numpy(), oof["p_oof"].to_numpy()
    m = classification_metrics(y, p, thr)
    c = st.columns(5)
    c[0].metric("Recall", f"{m['recall']:.2f}")
    c[1].metric("Precision", f"{m['precision']:.2f}")
    c[2].metric("F1", f"{m['f1']:.2f}")
    c[3].metric("Customers flagged", utils.pct(m["flag_rate"]))
    c[4].metric("Lift vs base rate", f"{m['lift']:.2f}×")
    if m["flag_rate"] > config.MAX_FLAG_RATE:
        st.warning(f"This threshold flags more than the {utils.pct(config.MAX_FLAG_RATE, 0)} Collections can work.")
    grid = np.linspace(0.05, 0.95, 91)
    sweep = pd.DataFrame([classification_metrics(y, p, t) for t in grid])
    fig = go.Figure()
    for k, lab in [("recall", "Recall"), ("precision", "Precision"), ("f1", "F1"), ("flag_rate", "Share flagged")]:
        fig.add_trace(go.Scatter(x=sweep["threshold"], y=sweep[k], mode="lines", name=lab))
    fig.add_vline(x=thr, line_dash="dash")
    fig.update_layout(title="Trade-off as the threshold moves (out-of-fold predictions, all customers)",
                      xaxis_title="Threshold", yaxis_title="Value")
    st.plotly_chart(fig)
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    st.plotly_chart(px.imshow(cm, text_auto=True, x=["Predicted OK", "Predicted delinquent"],
                              y=["Actually OK", "Actually delinquent"], color_continuous_scale="Blues",
                              title="Confusion matrix at this threshold", height=380))

with tabs[3]:
    cal = utils.table("calibration_test")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cal["mean_predicted"], y=cal["observed_rate"], mode="lines+markers", name="model"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash"), name="perfect"))
    fig.update_layout(title="Calibration (test set, 5 score bins)", xaxis_title="Mean predicted probability",
                      yaxis_title="Observed delinquency rate")
    st.plotly_chart(fig)
    st.dataframe(cal.round(3), hide_index=True)
    st.caption("Class weighting shifts probabilities upward, so tiers are based on the threshold, not on the raw probability alone.")

with tabs[4]:
    st.markdown("**Reference strategies (test set)**")
    st.dataframe(utils.table("baselines_test").round(3), hide_index=True)
    st.markdown("**Regularisation tuning (logistic regression, 5-fold CV)**")
    tune = utils.table("logreg_tuning")
    st.plotly_chart(px.line(tune, x="C", y=["train_auc", "cv_auc"], markers=True, log_x=True,
                            title="AUC vs regularisation strength C"))
