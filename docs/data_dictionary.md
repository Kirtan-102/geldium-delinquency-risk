# Data dictionary: documented vs observed

Source: `data/raw/delinquency_dataset.csv` (500 customers, 19 columns), converted from the supplied workbook
`data/raw/original/Delinquency_prediction_dataset__3_.xlsx`. Documented meanings follow `docs/Dataset_Description_Guide.pdf`.

| Column | Documented | What the file actually contains | Handling |
|---|---|---|---|
| Customer_ID | Unique ID | `CUST0001`... unique | Dropped from model inputs |
| Age | Years | 18-74 | **Not a model input**; used for fairness audit (`Age_Band`) |
| Income | Annual USD, may be missing | 39 missing (7.8%) | Median-impute in pipeline + "was missing" flag |
| Credit_Score | 300-850 | 2 missing; range ~301-847 | Median-impute + flag |
| Credit_Utilization | Percent 0-100 | **Fraction 0-1**; 4 values slightly above 1 | Kept as fraction (`clean()` auto-detects percent input) |
| Missed_Payments | Count, past 12 months | 0-6 | Used as-is |
| Delinquent_Account | Target 0/1 | 16% = 1 (80 of 500) | Label |
| Loan_Balance | Outstanding USD | 29 missing (5.8%) | Median-impute + flag |
| Debt_to_Income_Ratio | Percent 0-100 | **Fraction 0-1** | Kept as fraction |
| Employment_Status | Employed / Unemployed / Self-Employed | 6 spellings: `Employed`, `employed`, `EMP`, `Unemployed`, `Self-employed`, `retired` | Merged to 4 categories (Employed, Self-employed, Unemployed, Retired) |
| Account_Tenure | Years | 0-19 | Used as-is |
| Credit_Card_Type | Standard / Gold / Platinum | Also `Business`, `Student` | One-hot encoded |
| Location | City/region | 5 cities | **Not a model input** (possible proxy); fairness audit only |
| Month_1 ... Month_6 | Coded 0/1/2 | **Text**: `On-time` / `Late` / `Missed` | Converted to 0/1/2, then summarised into `late_months`, `missed_months`, `recent_3m` |

## Engineered features
| Feature | Definition |
|---|---|
| late_months | Count of months coded Late (1) |
| missed_months | Count of months coded Missed (2) |
| recent_3m | Sum of codes for Month_4..Month_6 (is behaviour getting worse?) |
