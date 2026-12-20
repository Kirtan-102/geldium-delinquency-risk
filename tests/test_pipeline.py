"""Smoke and unit tests. Run with:  pytest -q"""
import numpy as np
import pandas as pd
import pytest

from geldium import config
from geldium.cleaning import clean, standardise_employment
from geldium.data_loader import load_clean, load_raw, split_xy
from geldium.evaluation import bootstrap_ci, classification_metrics, validation_gate
from geldium.fairness import group_audit, wilson_interval
from geldium.features import FeatureEngineer
from geldium.modeling import assign_tier, build_pipeline, choose_threshold


@pytest.fixture(scope="module")
def df():
    return load_clean()


def test_dataset_shape_and_target(df):
    assert df.shape[0] == 500
    assert set(df[config.TARGET].unique()) == {0, 1}
    assert df[config.TARGET].mean() == pytest.approx(0.16)


def test_employment_labels_are_merged():
    s = pd.Series(["EMP", "employed", "Employed", "retired", "Unemployed", "Self-employed", np.nan])
    out = standardise_employment(s)
    assert set(out.dropna()) == {"Employed", "Retired", "Unemployed", "Self-employed"}
    assert out.iloc[:3].nunique() == 1


def test_payment_months_numeric(df):
    for col in config.MONTH_COLS:
        assert pd.api.types.is_numeric_dtype(df[col])
        assert set(df[col].unique()) <= {0, 1, 2}


def test_clean_rescales_percent_inputs():
    raw = pd.DataFrame({"Credit_Utilization": [45.0, 80.0], "Debt_to_Income_Ratio": [30.0, 50.0]})
    out = clean(raw)
    assert out["Credit_Utilization"].max() <= 1.0
    out2 = clean(pd.DataFrame({"Credit_Utilization": [0.5]}), ratio_scale="fraction")
    assert out2["Credit_Utilization"].iloc[0] == 0.5


def test_feature_engineering_counts():
    row = {c: 0 for c in config.MONTH_COLS}
    row.update({"Month_1": 1, "Month_2": 2, "Month_3": 1, "Month_4": 0, "Month_5": 2, "Month_6": 1})
    out = FeatureEngineer().fit_transform(pd.DataFrame([row]))
    assert out["late_months"].iloc[0] == 3
    assert out["missed_months"].iloc[0] == 2
    assert out["recent_3m"].iloc[0] == 3  # 0 + 2 + 1


def test_pipeline_fits_predicts_and_ignores_excluded_columns(df):
    X, y = split_xy(df)
    pipe = build_pipeline("logistic_regression").fit(X, y)
    p = pipe.predict_proba(X)[:, 1]
    assert p.shape == (500,) and ((p >= 0) & (p <= 1)).all()
    used = set(pipe[:-1].get_feature_names_out())
    assert not any(c.startswith(("Age", "Location", "Customer_ID")) for c in used)
    # changing an excluded column must not change the score
    X2 = X.copy()
    X2["Age"], X2["Location"] = 99, "Nowhere"
    assert np.allclose(pipe.predict_proba(X2)[:, 1], p)


def test_missing_values_are_handled(df):
    X, y = split_xy(df)
    X = X.copy()
    X.loc[X.index[:5], ["Income", "Loan_Balance", "Credit_Score"]] = np.nan
    pipe = build_pipeline().fit(X, y)
    assert not np.isnan(pipe.predict_proba(X)[:, 1]).any()


def test_threshold_respects_capacity_cap():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.16, 500)
    p = rng.random(500)
    t = choose_threshold(y, p, max_flag_rate=0.30)
    assert (p >= t).mean() <= 0.30 + 1e-9


def test_tiers_are_ordered():
    tiers = assign_tier([0.1, 0.4, 0.9], threshold=0.5)
    assert list(tiers) == ["Low", "Medium", "High"]


def test_metrics_and_bootstrap_perfect_model():
    y = np.array([0] * 80 + [1] * 20)
    p = np.array([0.1] * 80 + [0.9] * 20)
    m = classification_metrics(y, p, 0.5)
    assert m["recall"] == 1 and m["precision"] == 1 and m["roc_auc"] == 1
    ci = bootstrap_ci(y, p, 0.5, n_boot=50)
    assert ci["roc_auc"][0] == 1.0


def test_validation_gate_levels():
    assert validation_gate(0.50, 0.50, 1.0)["status"] == "FAIL"
    assert validation_gate(0.65, 0.66, 1.2)["status"] == "REVIEW"
    assert validation_gate(0.75, 0.74, 1.8)["status"] == "PASS"


def test_fairness_audit_flags_disparate_impact():
    d = pd.DataFrame({
        "g": ["A"] * 100 + ["B"] * 100,
        "y_true": [0, 1] * 100,
        "p_oof": [0.9] * 60 + [0.1] * 40 + [0.9] * 20 + [0.1] * 80,
    })
    a = group_audit(d, "g", threshold=0.5).set_index("group")
    assert a.loc["A", "flag_rate"] == pytest.approx(0.6)
    assert a.loc["B", "flag_rate"] == pytest.approx(0.2)
    assert "REVIEW" in set(a["di_status"])


def test_wilson_interval_bounds():
    lo, hi = wilson_interval(10, 100)
    assert 0 <= lo < 0.10 < hi <= 1


def test_score_end_to_end(df, tmp_path):
    from geldium.predict import score
    from geldium.training import run_training

    run_training(save=True, verbose=False)
    raw = load_raw().drop(columns=[config.TARGET]).head(10)
    out = score(raw, with_reasons=True)
    assert {"delinquency_probability", "risk_tier", "top_reasons"} <= set(out.columns)
    assert out["risk_tier"].isin(["Low", "Medium", "High"]).all()
    with pytest.raises(ValueError):
        score(raw.drop(columns=["Credit_Score"]))
