"""Central configuration: paths, column names, modelling choices and policy thresholds.

Everything a reviewer may want to change (feature lists, thresholds, fairness groups)
lives here so the notebooks, scripts and dashboard always agree.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "delinquency_dataset.csv"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
TABLES_DIR = REPORTS_DIR / "tables"

MODEL_PATH = MODELS_DIR / "delinquency_model.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"

# --------------------------------------------------------------------------- columns
TARGET = "Delinquent_Account"
ID_COL = "Customer_ID"
MONTH_COLS = [f"Month_{i}" for i in range(1, 7)]

# Payment-history coding from the Dataset Description Guide: 0 = on-time, 1 = late, 2 = missed.
PAYMENT_MAP = {"on-time": 0, "ontime": 0, "late": 1, "missed": 2}
PAYMENT_LABELS = {0: "On-time", 1: "Late", 2: "Missed"}

# Six spellings in the raw file collapse to four categories.
EMPLOYMENT_MAP = {
    "employed": "Employed",
    "emp": "Employed",
    "unemployed": "Unemployed",
    "self-employed": "Self-employed",
    "self employed": "Self-employed",
    "retired": "Retired",
}

# Engineered by geldium.features.FeatureEngineer
ENGINEERED_FEATURES = ["late_months", "missed_months", "recent_3m"]

# Model inputs (Section 1.3 / 1.5 of the Model Plan).
NUMERIC_FEATURES = [
    "Missed_Payments",
    "late_months",
    "missed_months",
    "recent_3m",
    "Credit_Utilization",
    "Debt_to_Income_Ratio",
    "Credit_Score",
    "Income",
    "Loan_Balance",
    "Account_Tenure",
]
CATEGORICAL_FEATURES = ["Employment_Status", "Credit_Card_Type"]

# Deliberately NOT used for scoring (see Model Plan, 1.3):
#   Customer_ID -> identifier;  Location -> possible proxy for protected traits;
#   Age -> held back for fairness auditing pending compliance review.
EXCLUDED_FROM_MODEL = [ID_COL, "Location", "Age"]

# Columns a user must supply to score a customer.
REQUIRED_SCORING_COLUMNS = [
    "Missed_Payments",
    "Credit_Utilization",
    "Debt_to_Income_Ratio",
    "Credit_Score",
    "Income",
    "Loan_Balance",
    "Account_Tenure",
    "Employment_Status",
    "Credit_Card_Type",
    *MONTH_COLS,
]
# Columns that may legitimately be blank (they are imputed with the training median).
NULLABLE_COLUMNS = ["Income", "Loan_Balance", "Credit_Score"]

# --------------------------------------------------------------------------- modelling
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
LOGREG_C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
BOOTSTRAP_ROUNDS = 1000

# Decision threshold: maximise F-beta (recall-weighted) subject to a Collections capacity limit.
THRESHOLD_BETA = 2.0
MAX_FLAG_RATE = 0.40  # Collections can only work ~40% of the book
TIER_MEDIUM_FACTOR = 0.75  # Medium tier starts at 75% of the High threshold

# --------------------------------------------------------------------------- validation gate
AUC_GATE_PASS = 0.70  # Model Plan 3.2: "about 0.70 acceptable for a first release"
AUC_GATE_FAIL = 0.60  # below this -> do not deploy (Model Plan 3.3)

# --------------------------------------------------------------------------- fairness
AGE_BINS = [17, 30, 45, 60, 120]
AGE_LABELS = ["18-30", "31-45", "46-60", "61+"]
FAIRNESS_GROUPS = ["Age_Band", "Location", "Employment_Status", "Credit_Card_Type"]
DI_LOWER, DI_UPPER = 0.80, 1.25  # disparate-impact review band
MIN_POSITIVES_PER_GROUP = 10  # below this, group metrics are flagged as unreliable

# --------------------------------------------------------------------------- business
# Illustrative only - to be confirmed with the Head of Collections.
INTERVENTIONS = {
    "Low": "Monitor. No outreach; keep standard statement and reminder cycle.",
    "Medium": "Proactive reminder: SMS / e-mail before the due date and a self-serve payment link.",
    "High": "Early-contact: phone call from Collections, offer a payment plan or hardship option.",
}
