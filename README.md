## Problem Statement

Geldium Finance is a credit card company that loses money when customers fall behind on payments. Collecting late is expensive and unpleasant for the customer. If the company knew early who is at risk, the Collections team could send a reminder or offer a payment plan before the account goes bad.

**Goal:** predict which customers are likely to become delinquent, and explain why, in a way the Head of Collections can understand and trust.

## Approach

- **Task:** binary classification. The target is `Delinquent_Account` (1 = delinquent, 0 = not).
- **Data:** 500 customers, 80 delinquent (16%). The rarity of delinquent customers means accuracy alone is misleading, so I use recall, precision, F1 and AUC.
- **Pipeline:** data cleaning, missing-value handling (median imputation plus a "was missing" flag), feature engineering from monthly payment history, and a stratified train/test split (80/20).
- **Models compared:** baseline, logistic regression (chosen for interpretability), decision tree, random forest and gradient boosting, using 5-fold cross-validation.
- **No data leakage:** imputation and scaling are fitted inside the pipeline on training data only. The threshold is chosen on validation data, never on the test set.
- **Responsible use:** a fairness audit (disparate impact, demographic parity, equalized odds), per-customer explanations, and a validation gate (AUC below 0.60 means FAIL, do not deploy).
- **Deliverables:** reusable Python package, 4 notebooks, 14 automated tests, and a 6-page Streamlit dashboard.

## Key Finding

This dataset does not contain enough signal to predict delinquency. Cross-validated AUC is about 0.5 and test AUC is 0.39 (95% interval about 0.23 to 0.58, which includes 0.5, so no better than chance).

I confirmed the pipeline itself is correct with control experiments: shuffled labels gave AUC 0.48, while data with a planted signal gave AUC 0.81. So the limitation is the data, not the code. The validation gate reports **FAIL**, and the model should not be used to treat real customers.

**What I would do next:** confirm how the label is defined and timed, collect more and richer data (payment amounts, recent credit enquiries, employment stability), run a controlled pilot, re-validate with the same pipeline, then do fairness sign-off.

*Built with AI-assisted development (Claude, Cursor). Dataset from the Tata iQ Forage job simulation, used for learning.*

---

# Geldium Delinquency Risk: modelling toolkit

Python project for **Tata iQ × Geldium Finance**. It turns the *Predictive Model Plan* (`docs/`) into runnable code:
EDA and training notebooks, a reusable Python package, command-line scripts, tests and a Streamlit dashboard for the Head of Collections.

> **Read this first: current result.** On the supplied dataset (500 customers, 80 delinquent) the model does **not** beat chance:
> cross-validated AUC ≈ 0.5 and test AUC ≈ 0.4 (with a very wide confidence interval). No single feature separates delinquent customers either
> (univariate AUCs 0.47-0.53, none significant after multiple-testing correction). The project's **validation gate therefore reports `FAIL`**
> and the dashboard says so on every page. That is the intended behaviour of the Model Plan (Section 3.3): the tooling works and is honest;
> the *data* is the limiting factor. Do not use scores to treat real customers differently until the gate passes.

---
## Screenshots

**Home**: key numbers and the validation gate result (FAIL)

![Dashboard home](docs/dashboard.png)

**EDA**: data quality, missing values and risk drivers

![EDA page](docs/eda.png)

**Model Performance**: model comparison, ROC curve and threshold explorer

![Model performance](docs/model_performance.png)

**Fairness**: disparate impact and parity checks by customer group

![Fairness page](docs/fairness.png)

**Explainability**: which factors push risk up or down

![Explainability page](docs/explainability.png)
![Explainability page](docs/explainability1.png)

## 1 · Quick start (VS Code)

Requires **Python 3.10+** (3.9 should work).

```bash
# 1. open the folder in VS Code:  File > Open Folder > geldium-delinquency-risk
# 2. create and activate a virtual environment (VS Code terminal)

# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate

# 3. install
python -m pip install -r requirements.txt
pip install -e .            # optional: makes `import geldium` work anywhere

# 4. check everything works
python -m pytest -q                 # 14 tests, ~20 s

# 5. train (writes models/ and reports/tables/)
python scripts/train.py

# 6. launch the dashboard
streamlit run app/Home.py   # opens http://localhost:8501
```

If PowerShell blocks activation: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
In VS Code press **Ctrl+Shift+P → Python: Select Interpreter** and pick `.venv`. For notebooks choose that same kernel (top-right).
The dashboard trains the model automatically on first launch if you skip step 5.

## 2 · Project structure

```
geldium-delinquency-risk/
├── README.md
├── requirements.txt / requirements-optional.txt / pyproject.toml
├── data/
│   ├── raw/delinquency_dataset.csv        <- dataset used by the code (CSV copy of the workbook)
│   ├── raw/original/…xlsx                 <- the file you supplied (unchanged)
│   └── processed/
├── docs/                                  <- Model Plan (docx), dataset guide (pdf), data_dictionary.md
├── notebooks/                             <- run in order
│   ├── 01_eda.ipynb                       <- data quality, missingness, relationships, signal check
│   ├── 02_feature_engineering.ipynb       <- features, imputation, proxy check, leak-free preprocessing
│   ├── 03_model_training.ipynb            <- model comparison, tuning, threshold, save
│   └── 04_evaluation_and_fairness.ipynb   <- test metrics + CIs, gate, fairness, explanations
├── src/geldium/                           <- the reusable package (single source of truth)
│   ├── config.py        paths, feature lists, thresholds, fairness groups, interventions
│   ├── data_loader.py   load raw / cleaned data
│   ├── cleaning.py      label & type standardisation, data-quality report
│   ├── features.py      FeatureEngineer (late/missed months, recent trend), Age_Band
│   ├── modeling.py      pipelines (impute -> scale -> encode -> model), CV, tuning, threshold, tiers
│   ├── evaluation.py    metrics, bootstrap CIs, calibration, baselines, validation gate
│   ├── fairness.py      disparate impact, demographic parity, equalized odds, Wilson intervals
│   ├── explain.py       coefficients, odds ratios, per-customer reasons, permutation importance
│   ├── training.py      run_training(): the full pipeline end-to-end
│   └── predict.py       score new customers
├── scripts/  train.py · score.py
├── app/      Home.py + pages/ (EDA · Model Performance · Fairness · Explainability · Score Customers)
├── tests/    14 unit / smoke tests
├── models/ reports/tables/                <- generated by training
└── .vscode/  settings, debug configs, recommended extensions
```

## 3 · How it maps to the Model Plan

| Plan section | Where it lives |
|---|---|
| 1.2 Chosen model: L2 logistic regression, class-weighted | `modeling.py → get_classifier("logistic_regression")` |
| 1.3 Top-5 features, exclusions (Customer_ID, Location, Age) | `config.py → NUMERIC_FEATURES, EXCLUDED_FROM_MODEL` |
| 1.4 Workflow steps 1-9 | `training.py → run_training()` (each step logged `[1/8]…[8/8]`) |
| 1.6 EDA findings | `01_eda.ipynb`, dashboard **EDA** page |
| 2 Justification (simple vs complex) | `compare_models()`, `03_model_training.ipynb`, dashboard **Model Performance** |
| 3.1 Validation: stratified CV, hold-out, bootstrap CIs | `modeling.py`, `evaluation.bootstrap_ci` |
| 3.2 Metrics: recall, precision, F1, AUC, PR-AUC, confusion matrix, calibration | `evaluation.py`, **Model Performance** page |
| 3.3 When to improve: decision rules | `evaluation.validation_gate()`, notebook 04 section 7 |
| 3.4 Bias: disparate impact, parity, equalized odds | `fairness.py`, **Fairness** page |
| 3.5 Ethics: supportive use, transparency, monitoring | **Score Customers** page (reasons + suggested supportive action), README |

## 4 · Using it

**Notebooks:** open in VS Code, select the `.venv` kernel, *Run All* in order 01 → 04. They ship with outputs already executed.

**Scripts**
```bash
python scripts/train.py                              # train + evaluate + save
python scripts/score.py --input new.csv --output scored.csv --reasons
```
The scoring file needs the columns in `config.REQUIRED_SCORING_COLUMNS` (Income, Loan_Balance, Credit_Score may be blank;
payment months may be `On-time/Late/Missed` or 0/1/2). The dashboard's **Score Customers → Batch** tab offers a ready-made template.

**Python**
```python
from geldium.training import run_training
from geldium.predict import score
meta = run_training()          # trains, saves, returns metrics + gate
scored = score(new_customers_df, with_reasons=True)
```

**Change a setting** in `src/geldium/config.py` (threshold capacity, AUC gate, feature lists, fairness groups), then re-run `python scripts/train.py`.

## 5 · Design decisions worth knowing

* **No leakage:** imputation, scaling and encoding sit *inside* the sklearn `Pipeline`, so they are fitted on training folds only.
* **Test set used once.** Model choice and the decision threshold use training data (cross-validation / out-of-fold predictions).
* **Threshold = max F2 subject to a capacity cap** (`MAX_FLAG_RATE = 40%`). Without a cap, a weak model's best F2 is "flag everybody".
* **Probabilities are shifted up** by `class_weight="balanced"`; read scores against the threshold, not as literal percentages.
* **Fairness audit uses out-of-fold predictions for all 500 customers** (more data than the 100-row test set). Group sizes remain small
  (≈75-140 customers, 10-30 delinquent), so intervals and `low_sample` flags matter.
* **Explanations** for the linear model are exact (coefficient × deviation from the typical customer = SHAP value); no `shap` install needed.
* **Reported CV AUC after tuning is slightly optimistic** (best of 7 settings on the same folds); the untouched test AUC is the honest figure.

## 6 · Known limitations

1. **Weak signal in this sample** (see the box at the top). Expect coefficients to be noisy, and several have the "wrong" sign versus credit-risk theory
   (notebook 04 §6).
2. **Absent risk factors:** the brief names recent credit activity and employment/income *stability*; the dataset has neither.
3. **Small data:** 80 delinquent customers; test-set intervals span roughly ±0.2 AUC.
4. **Payments don't cluster** in this file (P(miss | previous miss) ≈ P(miss)), unlike the guide's rule of thumb. Worth checking how the data was produced.
5. Utilisation/DTI are stored as fractions although the dictionary says percent; `clean()` handles both.
6. Intervention text in `config.INTERVENTIONS` is illustrative; confirm with the Head of Collections and Compliance.

## 7 · Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: geldium` in a notebook | Select the `.venv` kernel; notebooks also auto-add `src/` to the path |
| `No trained model found` | `python scripts/train.py` |
| Dashboard shows stale numbers | Click **Retrain model** in the sidebar |
| Pickle/sklearn version warning | Delete `models/*.joblib` and retrain with your installed scikit-learn |
| Excel read error | Use the CSV in `data/raw/`; the original workbook uses "strict" Open XML that pandas can't always read |
| Port busy | `streamlit run app/Home.py --server.port 8502` |

## 8 · Suggested next steps

1. Obtain richer data (recent credit activity, employment stability, payment amounts, more customers) and confirm how `Delinquent_Account` is defined and timed relative to the features.
2. Re-run notebooks 03-04; proceed only if the gate reports `PASS`.
3. Fairness sign-off with Compliance; pilot with human review; monitor drift monthly and re-validate quarterly.

## 9 · Proposed collections workflow (design only, not deployed)

The model currently fails the validation gate, so none of this is switched on. It describes how the toolkit would be used once richer data passes the gate.

* **Risk tiers:** the model gives each customer a Low / Medium / High risk tier, combined with simple business rules.
* **Supportive actions only:** reminders, payment plans or hardship support. Scores are never used for penalties.
* **Human oversight:** automation is limited to routine reminders. People review high-risk, sensitive or complex cases before any significant action.
* **Pilot first:** a small, time-limited pilot on one customer segment with a control group, and a success measure (for example, change in 30+ day delinquency versus the control group) agreed in advance.
* **Guardrails:** a fairness audit before every release, a plain-language reason for each score, Compliance sign-off, and monthly drift monitoring with quarterly re-validation.
* **Learning loop:** track repayment and engagement results, then retrain and re-run the validation gate on new data.

## 10· Conclusion

This project set out to predict which credit card customers are likely to become delinquent, so that a Collections team could offer help early.

**What was delivered**
* A complete, tested pipeline: data cleaning, feature engineering, model comparison, threshold selection, evaluation, fairness audit and explanations.
* A reusable Python package, 4 notebooks, 14 automated tests and a 6-page Streamlit dashboard that a non-technical user can open.
* A validation gate that decides, using clear rules, whether a model is safe to use.

**What was found**
* On this dataset (500 customers, 80 delinquent), the model performs no better than chance: cross-validated AUC is about 0.5, and the test-set interval includes 0.5.
* Control experiments show the code is correct: shuffled labels give AUC 0.48, while data with a planted signal gives AUC 0.81. The limitation is the data, not the pipeline.

**Decision**
The validation gate reports **FAIL**, so the scores must not be used to treat real customers differently. Reporting this honestly is the correct outcome. Deploying a model with no predictive skill would cause harm.

**What I learned**
* Accuracy is misleading when only 16% of cases are positive, so recall, precision and AUC matter more.
* Preventing data leakage (fitting imputation and scaling only on training data) is essential for trustworthy results.
* A good project tests its own claims, including admitting when a model does not work.

**Next steps:** richer data (payment amounts, recent credit enquiries, employment stability), confirmation of how the label is defined and timed, a controlled pilot, re-validation with the same pipeline, then fairness sign-off and ongoing monitoring.
