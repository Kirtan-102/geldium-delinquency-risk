"""End-to-end training run (Model Plan, workflow steps 1-9).

``run_training()`` is the single source of truth: the CLI script, the notebooks and the Streamlit
dashboard all call it, so every number you see comes from the same code path.
"""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from . import __version__, config
from .data_loader import load_clean, load_raw, split_xy
from .cleaning import data_quality_report
from .evaluation import (
    baseline_metrics, bootstrap_ci, calibration_table, classification_metrics, validation_gate,
)
from .explain import background_mean, coefficient_table, feature_group_importance, permutation_importance_table
from .fairness import full_fairness_audit
from .features import add_age_band
from .modeling import (
    assign_tier, build_pipeline, choose_threshold, compare_models, out_of_fold_proba,
    tune_logistic_regression,
)


def _save_table(df: pd.DataFrame, name: str) -> None:
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.TABLES_DIR / f"{name}.csv", index=False)


def run_training(data_path: str | Path | None = None, save: bool = True, verbose: bool = True) -> dict:
    """Train, validate, audit and (optionally) save the model. Returns the metadata dictionary."""
    log = print if verbose else (lambda *a, **k: None)

    # 1-2. ingest + standardise ---------------------------------------------------------------
    raw = load_raw(data_path)
    df = add_age_band(load_clean(data_path))
    quality = data_quality_report(raw)
    X, y = split_xy(df)
    log(f"[1/8] Loaded {len(df)} customers, {y.mean():.1%} delinquent")

    # 5. stratified split ---------------------------------------------------------------------
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE)
    log(f"[2/8] Train {len(X_tr)} / test {len(X_te)} (stratified)")

    # model comparison (CV on training data only) ---------------------------------------------
    comparison = compare_models(X_tr, y_tr)
    log("[3/8] Cross-validated comparison:\n" + comparison[["label", "cv_auc_mean", "cv_auc_std", "auc_gap"]]
        .round(3).to_string(index=False))

    # 6. tune + train the chosen model --------------------------------------------------------
    search = tune_logistic_regression(X_tr, y_tr)
    best_C = float(search.best_params_["clf__C"])
    pipeline = search.best_estimator_
    tuning = pd.DataFrame(search.cv_results_)[["param_clf__C", "mean_train_score", "mean_test_score", "std_test_score"]]
    tuning.columns = ["C", "train_auc", "cv_auc", "cv_auc_std"]
    log(f"[4/8] Tuned logistic regression: C={best_C} (CV AUC {search.best_score_:.3f})")

    # 7. threshold on validation (out-of-fold) predictions, never on the test set --------------
    oof_train = out_of_fold_proba(pipeline, X_tr, y_tr)
    threshold = choose_threshold(y_tr, oof_train)
    log(f"[5/8] Threshold {threshold:.3f} chosen on out-of-fold training predictions")

    # final evaluation on the untouched test set ----------------------------------------------
    p_te = pipeline.predict_proba(X_te)[:, 1]
    test_metrics = classification_metrics(y_te, p_te, threshold)
    test_ci = bootstrap_ci(y_te, p_te, threshold)
    log(f"[6/8] Test AUC {test_metrics['roc_auc']:.3f}  recall {test_metrics['recall']:.2f}  "
        f"precision {test_metrics['precision']:.2f}  (base rate {test_metrics['base_rate']:.2f})")

    # validation gate -------------------------------------------------------------------------
    lr_row = comparison.loc[comparison["model"] == "logistic_regression"].iloc[0]
    gate = validation_gate(float(search.best_score_), test_metrics["roc_auc"], test_metrics["lift"])
    log(f"[7/8] Validation gate: {gate['status']}")

    # fairness audit on out-of-fold predictions for ALL customers (bigger sample than the test set)
    oof_all = out_of_fold_proba(pipeline, X, y)
    audit_df = df[[config.ID_COL, "Age", "Age_Band", "Location", "Employment_Status", "Credit_Card_Type"]].copy()
    audit_df["y_true"] = y.values
    audit_df["p_oof"] = oof_all
    audit_df["risk_tier"] = assign_tier(oof_all, threshold)
    fair_detail, fair_summary = full_fairness_audit(audit_df, threshold)
    log("[8/8] Fairness audit complete")

    # explainability --------------------------------------------------------------------------
    coefs = coefficient_table(pipeline)
    group_imp = feature_group_importance(pipeline)
    perm = permutation_importance_table(pipeline, X_te, y_te)
    bg = background_mean(pipeline, X_tr)

    test_pred = X_te[[config.ID_COL]].copy()
    test_pred["y_true"], test_pred["p"] = y_te.values, p_te
    test_pred["risk_tier"] = assign_tier(p_te, threshold)

    metadata = {
        "version": __version__,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                        "pandas": pd.__version__, "numpy": np.__version__},
        "data": {"rows": int(len(df)), "delinquent": int(y.sum()), "delinquency_rate": float(y.mean()),
                 "train_rows": int(len(X_tr)), "test_rows": int(len(X_te))},
        "model": {"type": "LogisticRegression (L2, class_weight=balanced)", "C": best_C,
                  "numeric_features": config.NUMERIC_FEATURES, "categorical_features": config.CATEGORICAL_FEATURES,
                  "excluded_from_model": config.EXCLUDED_FROM_MODEL},
        "threshold": {"high": threshold, "medium": threshold * config.TIER_MEDIUM_FACTOR,
                      "beta": config.THRESHOLD_BETA, "max_flag_rate": config.MAX_FLAG_RATE},
        "cv": {"best_auc": float(search.best_score_), "folds": config.CV_FOLDS,
               "logreg_auc_std": float(lr_row["cv_auc_std"])},
        "test_metrics": test_metrics,
        "test_ci": {k: list(v) for k, v in test_ci.items()},
        "gate": gate,
        "fairness_summary": json.loads(fair_summary.to_json(orient="records")),
    }

    if save:
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": pipeline, "background_mean": bg, "threshold": threshold,
                     "feature_names": list(pipeline[:-1].get_feature_names_out())}, config.MODEL_PATH)
        config.METADATA_PATH.write_text(json.dumps(metadata, indent=2))
        for name, table in {
            "data_quality": quality, "model_comparison": comparison, "logreg_tuning": tuning,
            "baselines_test": baseline_metrics(y_te), "calibration_test": calibration_table(y_te, p_te),
            "coefficients": coefs, "feature_importance_grouped": group_imp,
            "permutation_importance_test": perm, "fairness_detail": fair_detail,
            "fairness_summary": fair_summary, "oof_predictions_all": audit_df,
            "test_predictions": test_pred,
        }.items():
            _save_table(table, name)
        log(f"Saved model -> {config.MODEL_PATH.relative_to(config.PROJECT_ROOT)}")
    return metadata


def artifacts_exist() -> bool:
    return config.MODEL_PATH.exists() and config.METADATA_PATH.exists()


def load_metadata() -> dict:
    return json.loads(config.METADATA_PATH.read_text())


def load_table(name: str) -> pd.DataFrame:
    return pd.read_csv(config.TABLES_DIR / f"{name}.csv")
