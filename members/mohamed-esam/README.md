# Mohamed Esam

Branch: mohamed-esam

## My work
- data_understanding_split.py: converts CHURN from -1/1 to 0/1, prints a summary of the data (rows, columns, churn rate, duplicates, missing values, IQR outlier check), and makes the stratified 80/20 train/test split (random_state=42). It creates train.csv, test.csv and missing_per_column.csv.
- missing_per_column.csv: percentage of missing values in each column (computed on the full dataset, for exploration only).

## Results
- Data: 50,000 rows and 231 columns (192 numeric, 38 text, and CHURN).
- Churn rate: 7.34%. Duplicate rows: 0.
- Missing values: 8,024,152 cells (69.47% of the data). 18 columns are completely empty, 153 columns have more than 95% missing, and only 21 columns have no missing values.
- 23 columns have a single value only (constant).
- Outliers (IQR rule), the most affected columns: Var113 (8,703 values), Var132 (8,252) and Var74 (6,004). Nothing was changed at this step.
- Split: 40,000 rows for train and 10,000 for test. Churn rate: 7.35% in train and 7.34% in test.

## Why these choices
- CHURN was converted to 0/1 so that 1 = churned, which is what the models and the metrics expect.
- The split was done before any cleaning, so the test set cannot influence a decision (no data leakage).
- stratify=CHURN keeps the same churn rate in train and test, because the classes are imbalanced.
- random_state=42 makes the split repeatable: everyone gets the same train and test sets.
- The test set is not touched until the final evaluation.
