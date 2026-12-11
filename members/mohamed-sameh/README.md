# Mohamed Sameh

Branch: mohamed-sameh

## My work
- src/data_prep.py: prepares the cleaned data for the models. Everything is learned from the train set only, then applied to the test set. It has load_clean() (returns X_train, X_test, y_train, y_test, not balanced), get_smote() (the SMOTE object, not applied) and prepare_new_data() (prepares new customers).
- data_prep_report.md: a report of the data preparation step.
- notebooks/churn_project_final.ipynb: the final notebook with the whole project (data processing, the four models, the final comparison and an extra experiment).
- data_processing.ipynb: only the data processing part (understand and split, clean, encode and scale, SMOTE), without the models.
  
## Results
- Input: train_cleaned.csv (40,000 rows) and test_cleaned.csv (10,000 rows), 78 columns each.
- Output: X_train (40,000 x 220) and X_test (10,000 x 220), no missing values.
- The 220 columns are: 43 numeric columns, 169 one-hot columns (from 23 text columns) and 8 frequency columns (from 8 text columns).
- 51 columns are scaled with StandardScaler (the 43 numeric and the 8 frequency columns).
- 3 columns were removed because they are exact copies of other columns: Var214, Var220, Var222.
- Extra experiment (XGBoost, 5-fold CV ROC-AUC on train): 0.7429 without balancing, 0.7400 with scale_pos_weight, 0.7418 with SMOTE 10%, 0.7182 with SMOTE 30% and 0.6922 with full SMOTE.

## Why these choices
- Everything is fit on train only, so the test set is never used to learn anything (no data leakage).
- One-hot encoding for text columns with up to 100 values (values under 1% are grouped as "other").
- Frequency encoding for text columns with more than 100 values (up to 13,336 values), because one-hot would create thousands of columns. It does not use the target.
- Scaling puts the columns on the same scale, which the SVM and other models need.
- SMOTE is only created, never applied in advance: it must be used on train only and inside the cross-validation. The extra experiment shows that full SMOTE lowers the ROC-AUC on this data, so the balancing amount matters.
