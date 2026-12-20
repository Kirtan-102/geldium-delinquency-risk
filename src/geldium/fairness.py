"""Group fairness audit (Model Plan, Section 3.4).

Age and Location are *not* model inputs, but outcomes are audited by them, plus Employment_Status
and Credit_Card_Type. GenAI is not an authority on bias - these are formal statistical checks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (float(max(0, centre - half)), float(min(1, centre + half)))


def group_audit(df: pd.DataFrame, group_col: str, y_col: str = "y_true", p_col: str = "p_oof",
                threshold: float = 0.5, reference: str | None = None) -> pd.DataFrame:
    """Per-group flag rate, TPR, FPR, precision and disparate-impact ratio.

    Disparate-impact ratio = group flag rate / reference-group flag rate (reference = largest group
    unless given). Ratios outside 0.8-1.25 are marked REVIEW.
    """
    d = df[[group_col, y_col, p_col]].dropna().copy()
    d["flag"] = d[p_col] >= threshold
    rows = []
    for g, sub in d.groupby(group_col, observed=True):
        pos, neg = sub[y_col] == 1, sub[y_col] == 0
        n, n_pos = len(sub), int(pos.sum())
        flagged = int(sub["flag"].sum())
        lo, hi = wilson_interval(flagged, n)
        rows.append({
            "group": str(g), "n": n, "delinquent_n": n_pos,
            "observed_rate": n_pos / n,
            "flag_rate": flagged / n, "flag_rate_ci_low": lo, "flag_rate_ci_high": hi,
            "tpr": float((sub["flag"] & pos).sum() / pos.sum()) if n_pos else np.nan,
            "fpr": float((sub["flag"] & neg).sum() / neg.sum()) if neg.sum() else np.nan,
            "precision": float((sub["flag"] & pos).sum() / flagged) if flagged else np.nan,
            "mean_score": float(sub[p_col].mean()),
            "low_sample": n_pos < config.MIN_POSITIVES_PER_GROUP,
        })
    out = pd.DataFrame(rows)
    ref = reference if reference is not None else out.sort_values("n", ascending=False)["group"].iloc[0]
    ref_rate = float(out.loc[out["group"] == ref, "flag_rate"].iloc[0])
    out["reference"] = out["group"] == ref
    out["di_ratio"] = out["flag_rate"] / ref_rate if ref_rate > 0 else np.nan
    out["di_status"] = np.where(
        out["di_ratio"].between(config.DI_LOWER, config.DI_UPPER), "OK", "REVIEW")
    out.loc[out["di_ratio"].isna(), "di_status"] = "n/a"
    out.insert(0, "attribute", group_col)
    return out


def fairness_summary(audit: pd.DataFrame) -> dict:
    """Headline gaps for one attribute: demographic-parity and equalized-odds differences."""
    reliable = audit[~audit["low_sample"]]
    use = reliable if len(reliable) >= 2 else audit
    return {
        "attribute": audit["attribute"].iloc[0],
        "demographic_parity_diff": float(use["flag_rate"].max() - use["flag_rate"].min()),
        "tpr_gap": float(use["tpr"].max() - use["tpr"].min()),
        "fpr_gap": float(use["fpr"].max() - use["fpr"].min()),
        "min_di_ratio": float(audit["di_ratio"].min()),
        "max_di_ratio": float(audit["di_ratio"].max()),
        "groups_flagged_review": int((audit["di_status"] == "REVIEW").sum()),
        "groups_low_sample": int(audit["low_sample"].sum()),
    }


def full_fairness_audit(df: pd.DataFrame, threshold: float, y_col: str = "y_true", p_col: str = "p_oof"):
    """Run every attribute in config.FAIRNESS_GROUPS. Returns (detail table, summary table)."""
    details, summaries = [], []
    for col in config.FAIRNESS_GROUPS:
        if col not in df.columns:
            continue
        a = group_audit(df, col, y_col, p_col, threshold)
        details.append(a)
        summaries.append(fairness_summary(a))
    return pd.concat(details, ignore_index=True), pd.DataFrame(summaries)
