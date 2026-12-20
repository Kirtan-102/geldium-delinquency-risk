"""Explainability for the logistic-regression model: coefficients, odds ratios and per-customer reasons.

For a linear model, ``coefficient x (value - training average)`` is exactly the SHAP value for that
feature (in log-odds), so no extra library is needed. Install ``shap`` (optional) for the same view
on the tree challenger models.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from . import config


def base_feature(name: str) -> str:
    """Map an encoded column name back to the original business feature."""
    if name.startswith("missingindicator_"):
        return name.replace("missingindicator_", "") + " (was missing)"
    for cat in config.CATEGORICAL_FEATURES:
        if name.startswith(cat + "_"):
            return cat
    return name


def coefficient_table(pipeline) -> pd.DataFrame:
    names = pipeline[:-1].get_feature_names_out()
    coef = pipeline[-1].coef_[0]
    out = pd.DataFrame({"encoded_feature": names, "feature": [base_feature(n) for n in names],
                        "coefficient": coef})
    out["odds_ratio"] = np.exp(out["coefficient"])
    out["direction"] = np.where(out["coefficient"] > 0, "raises risk", "lowers risk")
    return out.reindex(out["coefficient"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def feature_group_importance(pipeline) -> pd.DataFrame:
    """Sum of |coefficient| per business feature (one-hot dummies are grouped)."""
    t = coefficient_table(pipeline)
    g = t.assign(abs_coef=t["coefficient"].abs()).groupby("feature", as_index=False)["abs_coef"].sum()
    return g.sort_values("abs_coef", ascending=False).reset_index(drop=True)


def background_mean(pipeline, X_train: pd.DataFrame) -> np.ndarray:
    """Average encoded feature vector of the training data (the 'typical customer')."""
    return np.asarray(pipeline[:-1].transform(X_train)).mean(axis=0)


def local_contributions(pipeline, X_row: pd.DataFrame, bg_mean: np.ndarray, top_n: int = 5) -> pd.DataFrame:
    """Why did this customer get this score? Contribution of each business feature in log-odds."""
    names = pipeline[:-1].get_feature_names_out()
    xt = np.asarray(pipeline[:-1].transform(X_row))[0]
    contrib = pipeline[-1].coef_[0] * (xt - bg_mean)
    df = pd.DataFrame({"feature": [base_feature(n) for n in names], "contribution": contrib})
    df = df.groupby("feature", as_index=False)["contribution"].sum()
    row = X_row.iloc[0]
    eng = pipeline[0].transform(X_row).iloc[0]

    def show(f: str):
        src = eng if f in eng.index else row
        v = src.get(f.replace(" (was missing)", ""), np.nan)
        if " (was missing)" in f:
            return "missing" if pd.isna(row.get(f.replace(" (was missing)", ""), np.nan)) else "present"
        return v if not isinstance(v, float) else round(v, 3)

    df["customer_value"] = [str(show(f)) for f in df["feature"]]
    df["effect"] = np.where(df["contribution"] > 0, "raises risk", "lowers risk")
    df = df.reindex(df["contribution"].abs().sort_values(ascending=False).index)
    return df.head(top_n).reset_index(drop=True)


def permutation_importance_table(pipeline, X: pd.DataFrame, y: pd.Series, n_repeats: int = 20) -> pd.DataFrame:
    """Model-agnostic check: how much does AUC drop when a column is shuffled?"""
    cols = [c for c in config.REQUIRED_SCORING_COLUMNS if c in X.columns]
    r = permutation_importance(pipeline, X[cols], y, scoring="roc_auc", n_repeats=n_repeats,
                               random_state=config.RANDOM_STATE, n_jobs=1)
    out = pd.DataFrame({"feature": cols, "auc_drop_mean": r.importances_mean, "auc_drop_std": r.importances_std})
    return out.sort_values("auc_drop_mean", ascending=False).reset_index(drop=True)
