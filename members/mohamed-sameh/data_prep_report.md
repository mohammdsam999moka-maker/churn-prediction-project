# Data Preparation Report (Mohamed Sameh)

Step: prepare the cleaned data for modelling. Everything below is **fit on the train set only**, then applied to the test set.

## Input
- `data/processed/train_cleaned.csv` (40,000 rows) and `data/processed/test_cleaned.csv` (10,000 rows), produced by the cleaning step (78 columns incl. `CHURN`).
- Target `CHURN`: 0 = stayed, 1 = churned (7.3% churn in both train and test).

## What `src/data_prep.py` does

| Step | Columns | Method | Output |
|---|---|---|---|
| Drop redundant columns | `Var214`, `Var220`, `Var222` | Each is a 1-to-1 copy of another column (`Var200`, `Var198`), so no information is lost | -3 columns |
| Numeric scaling | 43 numeric | `StandardScaler` (mean 0, std 1) | 43 columns |
| Low-cardinality text (<= 100 values) | 23 columns | One-hot encoding, categories rarer than 1% grouped as "other", unseen values in test fall into "other" | 169 columns |
| High-cardinality text (> 100 values) | 8 columns | Frequency encoding (category -> share of train rows), then `StandardScaler`; unseen categories -> 0 | 8 columns |

Final shape: `X_train` (40000, 220), `X_test` (10000, 220). No NaN, no text columns, same columns in the same order.

## Why these choices
- **Fit on train only** avoids data leakage. Check: scaled train columns have mean 0.000000, test columns do not (max about 0.045).
- **Frequency encoding** instead of one-hot for columns with up to 13,336 values (one-hot would create thousands of columns); it does not use the target, so it cannot leak it.
- **Redundant columns removed** to avoid duplicated features.

## Public functions
```python
from src.data_prep import load_clean, get_smote, load_preprocessor

X_train, X_test, y_train, y_test = load_clean()          # encoded + scaled, NOT balanced
X_res, y_res = get_smote().fit_resample(X_train, y_train)  # balancing, TRAIN ONLY
```
- `load_clean()` also saves the fitted preprocessor to `models/preprocessor.joblib` (needed by the app for new customers).
- `get_smote()` returns an unfitted `SMOTE(random_state=42)`. After SMOTE: 37,062 / 37,062 per class. Test is never resampled.
- When using cross-validation, use `imblearn.pipeline.Pipeline` so SMOTE runs inside each fold only.

## Sanity check (simple baseline)
Logistic Regression, test ROC-AUC: **0.674** without SMOTE, **0.663** with SMOTE.
SMOTE did not help in this quick test, so compare it with `class_weight="balanced"` before choosing.

## Requirements
`scikit-learn`, `imbalanced-learn`, `joblib`, `pandas`

## Notes
- Data files are not stored in git. Put `train_cleaned.csv` and `test_cleaned.csv` in `data/processed/`.
- Do not use accuracy to evaluate models (92.7% by always predicting "stayed"). Use ROC-AUC, PR-AUC, F1, Recall.
