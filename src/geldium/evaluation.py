"""Metrics, bootstrap confidence intervals, calibration and the validation gate (Model Plan, Section 3)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, fbeta_score, roc_auc_score,
)

from . import config


def classification_metrics(y_true, p, threshold: float) -> dict:
    y_true, p = np.asarray(y_true).astype(int), np.asarray(p, dtype=float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    base_rate = float(y_true.mean())
    both = len(np.unique(y_true)) == 2
    return {
        "threshold": float(threshold),
        "accuracy": float((tp + tn) / len(y_true)),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(fbeta_score(y_true, pred, beta=1, zero_division=0)),
        "f2": float(fbeta_score(y_true, pred, beta=2, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, p)) if both else float("nan"),
        "pr_auc": float(average_precision_score(y_true, p)) if both else float("nan"),
        "brier": float(brier_score_loss(y_true, np.clip(p, 0, 1))),
        "flag_rate": float(pred.mean()),
        "base_rate": base_rate,
        "lift": float(precision / base_rate) if base_rate else float("nan"),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "n": int(len(y_true)), "n_positive": int(y_true.sum()),
    }


def bootstrap_ci(y_true, p, threshold: float, n_boot: int | None = None, seed: int | None = None,
                 metrics: tuple[str, ...] = ("roc_auc", "pr_auc", "recall", "precision", "f1")) -> dict:
    """95% bootstrap confidence intervals. Essential here: only ~80 delinquent customers exist."""
    n_boot = n_boot or config.BOOTSTRAP_ROUNDS
    rng = np.random.default_rng(config.RANDOM_STATE if seed is None else seed)
    y_true, p = np.asarray(y_true).astype(int), np.asarray(p, dtype=float)
    draws: dict[str, list[float]] = {m: [] for m in metrics}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        m = classification_metrics(y_true[idx], p[idx], threshold)
        for k in metrics:
            draws[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in draws.items() if v}


def baseline_metrics(y_true) -> pd.DataFrame:
    """'Flag nobody' and 'flag everybody' reference points (Model Plan 3.2, F1 row)."""
    y_true = np.asarray(y_true).astype(int)
    rows = []
    for name, p in [("Flag nobody", np.zeros(len(y_true))), ("Flag everybody", np.ones(len(y_true)))]:
        thr = 0.5
        m = classification_metrics(y_true, p, thr)
        rows.append({"strategy": name, **{k: m[k] for k in ("accuracy", "precision", "recall", "f1", "flag_rate")}})
    return pd.DataFrame(rows)


def calibration_table(y_true, p, n_bins: int = 5) -> pd.DataFrame:
    """Predicted vs observed delinquency by score quantile (does '30%' really mean ~30%?)."""
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(p)})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), q=n_bins, labels=False)
    out = df.groupby("bin").agg(mean_predicted=("p", "mean"), observed_rate=("y", "mean"), n=("y", "size"))
    return out.reset_index()


def validation_gate(cv_auc_mean: float, test_auc: float, lift: float) -> dict:
    """Apply the Model Plan's go/no-go rules (Section 3.3).

    PASS   : CV and test AUC both >= 0.70 and precision beats the base rate by >= 1.5x
    FAIL   : CV AUC < 0.60 (little better than random) - do not deploy
    REVIEW : anything in between
    """
    if np.isnan(test_auc):
        test_auc = 0.0
    if cv_auc_mean < config.AUC_GATE_FAIL:
        status = "FAIL"
        message = (
            f"Cross-validated AUC is {cv_auc_mean:.2f}, below {config.AUC_GATE_FAIL:.2f}: the model ranks "
            "customers no better than chance. Do NOT use scores to drive customer treatment. Revisit data "
            "quality and feature engineering, and request richer data (recent credit activity, employment "
            "stability) as set out in the Model Plan."
        )
    elif cv_auc_mean >= config.AUC_GATE_PASS and test_auc >= config.AUC_GATE_PASS and lift >= 1.5:
        status = "PASS"
        message = "Model meets the discrimination gate. Proceed to fairness sign-off and a monitored pilot."
    else:
        status = "REVIEW"
        message = (
            "Performance is between the fail and pass thresholds. Improve features / data and re-validate "
            "before any production use."
        )
    return {
        "status": status, "message": message,
        "cv_auc_mean": float(cv_auc_mean), "test_auc": float(test_auc), "lift": float(lift),
        "auc_pass_threshold": config.AUC_GATE_PASS, "auc_fail_threshold": config.AUC_GATE_FAIL,
    }
