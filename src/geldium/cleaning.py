"""Standardisation of the raw data (no imputation - that lives inside the model pipeline so it is
fitted on training data only and cannot leak information from the test set)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import config


def standardise_employment(s: pd.Series) -> pd.Series:
    """Merge EMP / employed / Employed -> 'Employed', etc."""
    key = s.astype("object").map(lambda v: str(v).strip().lower() if pd.notna(v) else np.nan)
    mapped = key.map(config.EMPLOYMENT_MAP)
    unknown = sorted(set(key.dropna()) - set(config.EMPLOYMENT_MAP))
    if unknown:
        warnings.warn(f"Unrecognised Employment_Status labels kept as 'Other': {unknown}")
        mapped = mapped.where(key.isna() | mapped.notna(), "Other")
    return mapped


def encode_payment_months(df: pd.DataFrame) -> pd.DataFrame:
    """Month_1..Month_6: 'On-time'/'Late'/'Missed' text -> 0/1/2 (numbers pass through)."""
    out = df.copy()
    for col in config.MONTH_COLS:
        if col not in out.columns:
            continue
        if pd.api.types.is_numeric_dtype(out[col]):
            continue
        coded = out[col].astype("object").map(
            lambda v: config.PAYMENT_MAP.get(str(v).strip().lower(), np.nan) if pd.notna(v) else np.nan
        )
        out[col] = pd.to_numeric(coded)
    return out


def _rescale_ratio(s: pd.Series, mode: str) -> pd.Series:
    """The raw file stores utilisation and DTI as fractions (0-1) although the data dictionary says
    percent. ``auto`` converts to fractions only if the column clearly looks like percentages."""
    if mode == "fraction":
        return s
    if mode == "percent":
        return s / 100.0
    return s / 100.0 if s.max(skipna=True) > 1.5 else s


def clean(df: pd.DataFrame, ratio_scale: str = "auto") -> pd.DataFrame:
    """Return a standardised copy of ``df``.

    ratio_scale: 'auto' | 'fraction' | 'percent' - how Credit_Utilization and
    Debt_to_Income_Ratio are expressed in the input.
    """
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]

    numeric = [
        "Age", "Income", "Credit_Score", "Credit_Utilization", "Missed_Payments", "Loan_Balance",
        "Debt_to_Income_Ratio", "Account_Tenure", config.TARGET,
    ]
    for col in numeric:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    if "Employment_Status" in out.columns:
        out["Employment_Status"] = standardise_employment(out["Employment_Status"])
    if "Credit_Card_Type" in out.columns:
        out["Credit_Card_Type"] = out["Credit_Card_Type"].astype("object").map(
            lambda v: str(v).strip().title() if pd.notna(v) else np.nan
        )
    if "Location" in out.columns:
        out["Location"] = out["Location"].astype("object").map(
            lambda v: str(v).strip() if pd.notna(v) else np.nan
        )

    for col in ("Credit_Utilization", "Debt_to_Income_Ratio"):
        if col in out.columns:
            out[col] = _rescale_ratio(out[col], ratio_scale)

    return encode_payment_months(out)


def data_quality_report(raw: pd.DataFrame) -> pd.DataFrame:
    """One-row-per-issue summary of what the EDA found in the *raw* file."""
    rows: list[dict] = []

    def add(check: str, count, detail: str = "") -> None:
        rows.append({"check": check, "count": count, "detail": detail})

    n = len(raw)
    add("Rows / columns", n, f"{raw.shape[1]} columns")
    if config.ID_COL in raw:
        add("Duplicate Customer_ID", int(raw[config.ID_COL].duplicated().sum()))
    add("Fully duplicated rows", int(raw.duplicated().sum()))

    for col, miss in raw.isna().sum().items():
        if miss:
            add(f"Missing: {col}", int(miss), f"{miss / n:.1%} of rows")

    if "Employment_Status" in raw:
        raw_n = raw["Employment_Status"].nunique()
        clean_n = standardise_employment(raw["Employment_Status"]).nunique()
        add("Employment_Status spellings", raw_n, f"collapse to {clean_n} categories")

    text_months = [c for c in config.MONTH_COLS if c in raw and not pd.api.types.is_numeric_dtype(raw[c])]
    if text_months:
        add("Payment months stored as text", len(text_months), "converted to 0/1/2")

    for col in ("Credit_Utilization", "Debt_to_Income_Ratio"):
        if col in raw:
            add(f"{col} stored as fraction (max {raw[col].max():.2f})", int((raw[col] > 1).sum()),
                "values above 1.0 (over 100%)")
    if "Credit_Score" in raw:
        bad = int(((raw["Credit_Score"] < 300) | (raw["Credit_Score"] > 850)).sum())
        add("Credit_Score outside 300-850", bad)
    if "Age" in raw:
        add("Age outside 18-100", int(((raw["Age"] < 18) | (raw["Age"] > 100)).sum()))
    if config.TARGET in raw:
        rate = raw[config.TARGET].mean()
        add("Delinquency rate", int(raw[config.TARGET].sum()),
            f"{rate:.1%} delinquent; 'flag nobody' accuracy = {1 - rate:.1%}")
    return pd.DataFrame(rows)
