# Mohamed Esam

Branch: mohamed-esam

## My work
- Data understanding: converted CHURN from -1/1 to 0/1, checked the number of rows and columns, the churn rate (about 7.3%), missing values per column and duplicate rows.
- Train/test split: 80% train and 20% test, stratified on CHURN. The split files (train.csv and test.csv) are shared outside git.
- missing_per_column.csv: percentage of missing values in each column (computed on the full dataset).
- data_understanding_split.py: converts CHURN to 0/1, prints the data summary (rows, columns, churn rate, duplicates, missing values, IQR outlier check), and makes the stratified 80/20 split (random_state=42) that creates train.csv, test.csv and missing_per_column.csv.
