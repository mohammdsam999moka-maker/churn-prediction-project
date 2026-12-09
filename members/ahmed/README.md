# Ahmed

Branch: ahmed

## My work
- clean_data.py: cleans the data. Every value used (columns to drop, outlier limits, means, most frequent values) is learned from the train set only, then applied to the test set.
  1. Removes the columns that are empty or have more than 95% missing values.
  2. Removes duplicate rows (train only).
  3. Clips the outliers with the IQR rule.
  4. Fills the missing values: the mean for numeric columns and the most frequent value for text columns.

## Results
- Columns: 231 -> 78 (153 columns removed, including the 18 empty ones).
- Rows: 40,000 in train and 10,000 in test. No duplicate rows were found, so none was removed.
- No missing values are left in train or in test.
- Outlier limits: Q1 - 1.5 x IQR and Q3 + 1.5 x IQR. 7 columns have IQR = 0, so they were not clipped.
- Outputs: train_cleaned.csv (40,000 x 78) and test_cleaned.csv (10,000 x 78).

## Why these choices
- Columns with more than 95% missing values have too little information to be useful.
- Outliers are clipped (not deleted) to keep all the rows, because only about 7% of the customers churn.
- The mean is computed after clipping, so extreme values do not pull it.
- Everything is learned from train only and then applied to test, to avoid data leakage.
- Note: 8 columns that were kept still have more than 50% missing values, so they were mostly filled with the mean.
