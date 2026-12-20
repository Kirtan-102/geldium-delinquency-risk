"""Feature engineering (Model Plan, workflow step 4)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from . import config


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Turn the six monthly payment codes (0 on-time / 1 late / 2 missed) into summary features.

    * ``late_months``   - number of months paid late
    * ``missed_months`` - number of months with a missed payment
    * ``recent_3m``     - sum of the codes for Month_4..Month_6 (is behaviour getting worse?)

    The transformer is stateless, so it cannot leak information between train and test.
    """

    def fit(self, X: pd.DataFrame, y=None):  # noqa: D401, N803
        self._check(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    @staticmethod
    def _check(X: pd.DataFrame) -> None:
        missing = [c for c in config.MONTH_COLS if c not in X.columns]
        if missing:
            raise ValueError(f"Missing payment-history columns: {missing}")

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        self._check(X)
        out = X.copy()
        months = out[config.MONTH_COLS].apply(pd.to_numeric, errors="coerce")
        out["late_months"] = (months == 1).sum(axis=1)
        out["missed_months"] = (months == 2).sum(axis=1)
        out["recent_3m"] = months[config.MONTH_COLS[3:]].sum(axis=1)
        return out

    def get_feature_names_out(self, input_features=None):
        base = list(input_features) if input_features is not None else list(self.feature_names_in_)
        return np.asarray(base + [c for c in config.ENGINEERED_FEATURES if c not in base], dtype=object)


def add_age_band(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``Age_Band`` (used only for fairness auditing, never as a model input)."""
    out = df.copy()
    if "Age" in out.columns:
        out["Age_Band"] = pd.cut(out["Age"], bins=config.AGE_BINS, labels=config.AGE_LABELS).astype("object")
    return out
