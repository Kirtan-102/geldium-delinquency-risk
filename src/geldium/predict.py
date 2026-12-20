"""Score new customers with the saved model."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from . import config
from .cleaning import clean
from .explain import local_contributions
from .modeling import assign_tier


def load_model() -> dict:
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError("No trained model found. Run:  python scripts/train.py")
    return joblib.load(config.MODEL_PATH)


def validate_input(df: pd.DataFrame) -> list[str]:
    """Return a list of human-readable problems (empty list = OK)."""
    problems = []
    missing_cols = [c for c in config.REQUIRED_SCORING_COLUMNS if c not in df.columns]
    if missing_cols:
        problems.append(f"Missing required columns: {missing_cols}")
    return problems


def score(df: pd.DataFrame, artifact: dict | None = None, ratio_scale: str = "auto",
          with_reasons: bool = False) -> pd.DataFrame:
    """Return the input with ``delinquency_probability`` and ``risk_tier`` columns appended."""
    artifact = artifact or load_model()
    problems = validate_input(df)
    if problems:
        raise ValueError("; ".join(problems))
    cleaned = clean(df, ratio_scale=ratio_scale)
    pipe, thr = artifact["pipeline"], artifact["threshold"]
    p = pipe.predict_proba(cleaned)[:, 1]
    out = df.copy()
    out["delinquency_probability"] = np.round(p, 4)
    out["risk_tier"] = assign_tier(p, thr)
    if with_reasons:
        reasons = []
        for i in range(len(cleaned)):
            c = local_contributions(pipe, cleaned.iloc[[i]], artifact["background_mean"], top_n=3)
            reasons.append("; ".join(f"{r.feature} ({r.effect})" for r in c.itertuples()))
        out["top_reasons"] = reasons
    return out


def explain_customer(df_one_row: pd.DataFrame, artifact: dict | None = None, ratio_scale: str = "auto",
                     top_n: int = 6) -> pd.DataFrame:
    artifact = artifact or load_model()
    cleaned = clean(df_one_row, ratio_scale=ratio_scale)
    return local_contributions(artifact["pipeline"], cleaned.iloc[[0]], artifact["background_mean"], top_n=top_n)
