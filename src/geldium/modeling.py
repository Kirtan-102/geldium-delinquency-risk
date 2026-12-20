"""Model definitions, cross-validated comparison, tuning and threshold choice."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from . import config
from .features import FeatureEngineer


def build_preprocessor() -> ColumnTransformer:
    """Median-impute (+ 'was missing' flags) and scale numerics; mode-impute and one-hot categoricals.

    Fitted inside every CV fold / on the training set only, so no test information leaks in.
    """
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(
        [("num", numeric, config.NUMERIC_FEATURES), ("cat", categorical, config.CATEGORICAL_FEATURES)],
        remainder="drop",              # Age, Location, Customer_ID, raw months are ignored
        sparse_threshold=0.0,          # always dense
        verbose_feature_names_out=False,
    )


def get_classifier(name: str):
    seed = config.RANDOM_STATE
    if name == "baseline_dummy":
        return DummyClassifier(strategy="prior")
    if name == "logistic_regression":
        return LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, random_state=seed)
    if name == "decision_tree":
        return DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, class_weight="balanced", random_state=seed)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                                      random_state=seed, n_jobs=1)
    if name == "gradient_boosting":
        return GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=2,
                                          subsample=0.8, random_state=seed)
    raise ValueError(f"Unknown model: {name}")


MODEL_NAMES = ["baseline_dummy", "logistic_regression", "decision_tree", "random_forest", "gradient_boosting"]
MODEL_LABELS = {
    "baseline_dummy": "Baseline (no skill)",
    "logistic_regression": "Logistic regression (chosen)",
    "decision_tree": "Decision tree (depth 3)",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting (challenger)",
}


def build_pipeline(name: str = "logistic_regression") -> Pipeline:
    return Pipeline([
        ("features", FeatureEngineer()),
        ("prep", build_preprocessor()),
        ("clf", get_classifier(name)),
    ])


def make_cv(n_splits: int | None = None) -> StratifiedKFold:
    return StratifiedKFold(n_splits or config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)


def compare_models(X: pd.DataFrame, y: pd.Series, names: list[str] | None = None) -> pd.DataFrame:
    """Stratified CV comparison. Reports train-vs-validation AUC so overfitting is visible."""
    rows = []
    for name in names or MODEL_NAMES:
        res = cross_validate(
            build_pipeline(name), X, y, cv=make_cv(),
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
            return_train_score=True, n_jobs=1,
        )
        rows.append({
            "model": name,
            "label": MODEL_LABELS[name],
            "cv_auc_mean": res["test_roc_auc"].mean(),
            "cv_auc_std": res["test_roc_auc"].std(),
            "train_auc_mean": res["train_roc_auc"].mean(),
            "auc_gap": res["train_roc_auc"].mean() - res["test_roc_auc"].mean(),
            "cv_pr_auc_mean": res["test_pr_auc"].mean(),
            "cv_pr_auc_std": res["test_pr_auc"].std(),
        })
    return pd.DataFrame(rows).sort_values("cv_auc_mean", ascending=False).reset_index(drop=True)


def tune_logistic_regression(X: pd.DataFrame, y: pd.Series) -> GridSearchCV:
    """Tune the regularisation strength C by stratified CV on AUC."""
    search = GridSearchCV(
        build_pipeline("logistic_regression"),
        param_grid={"clf__C": config.LOGREG_C_GRID},
        scoring="roc_auc", cv=make_cv(), refit=True, n_jobs=1, return_train_score=True,
    )
    return search.fit(X, y)


def out_of_fold_proba(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
    """Honest probabilities: every row is scored by a model that never saw it."""
    from sklearn.base import clone

    return cross_val_predict(clone(pipeline), X, y, cv=make_cv(), method="predict_proba")[:, 1]


def choose_threshold(y_true, p, beta: float | None = None, max_flag_rate: float | None = None) -> float:
    """Pick the decision threshold on *validation* predictions.

    Maximises F-beta (default beta=2, i.e. recall counts more than precision, as in the Model Plan)
    subject to Collections' capacity limit (max share of customers that may be flagged). The capacity
    limit stops the degenerate answer "flag everybody" when the model has little skill.
    """
    beta = config.THRESHOLD_BETA if beta is None else beta
    cap = config.MAX_FLAG_RATE if max_flag_rate is None else max_flag_rate
    y_true, p = np.asarray(y_true), np.asarray(p)
    best_t, best_score = None, -1.0
    for t in np.unique(np.round(p, 4)):
        pred = p >= t
        if pred.mean() > cap or pred.sum() == 0:
            continue
        score = fbeta_score(y_true, pred, beta=beta, zero_division=0)
        if score > best_score or (np.isclose(score, best_score) and best_t is not None and t > best_t):
            best_t, best_score = float(t), score
    if best_t is None:  # capacity cap excluded everything -> flag the top `cap` share
        best_t = float(np.quantile(p, 1 - cap))
    return best_t


def assign_tier(p, threshold: float, medium_factor: float | None = None) -> np.ndarray:
    """Low / Medium / High from a probability and the High threshold."""
    medium_factor = config.TIER_MEDIUM_FACTOR if medium_factor is None else medium_factor
    p = np.asarray(p, dtype=float)
    return np.where(p >= threshold, "High", np.where(p >= threshold * medium_factor, "Medium", "Low"))
