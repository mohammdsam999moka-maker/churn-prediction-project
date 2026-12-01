import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split

# 1) فتح الداتا وتحويل CHURN لـ 0 و 1 (الأصل -1 و 1)
df = pd.read_csv('KDDCup09_churn.csv', low_memory=False)
df['CHURN'] = df['CHURN'].map({-1: 0, 1: 1})

# 2) الأرقام
print('Rows:', df.shape[0], '| Columns:', df.shape[1])
print('Churn rate: %.2f%%' % (df['CHURN'].mean() * 100))
print('Duplicate rows:', df.duplicated().sum())

missing_pct = (df.isna().mean() * 100).round(2).sort_values(ascending=False)
missing_pct.rename('missing_pct').to_csv('missing_per_column.csv')
print('Total missing cells: %d (%.2f%%)' % (df.isna().sum().sum(), df.isna().sum().sum() / df.size * 100))
print('Completely empty columns:', (missing_pct == 100).sum())
print('Columns > 95%% missing: %d' % (missing_pct > 95).sum())
print('Columns with no missing:', (missing_pct == 0).sum())

num_cols = df.drop(columns='CHURN').select_dtypes('number').columns
cat_cols = df.drop(columns='CHURN').select_dtypes(exclude='number').columns
print('Numeric:', len(num_cols), '| Categorical:', len(cat_cols))
print('Constant columns:', [c for c in df.columns if df[c].nunique(dropna=True) <= 1 and c != 'CHURN'])

# الأرقام الغريبة (IQR) — فحص بس، من غير تعديل
def iqr_outliers(s):
    q1, q3 = s.quantile([.25, .75]); i = q3 - q1
    return ((s < q1 - 1.5 * i) | (s > q3 + 1.5 * i)).sum()

outliers = pd.Series({c: iqr_outliers(df[c].dropna()) for c in num_cols}).sort_values(ascending=False)
print(outliers.head(15))

# 3) التقسيم 80/20 stratified — الـ test محدش يلمسه
train, test = train_test_split(df, test_size=0.2, stratify=df['CHURN'], random_state=42)
print(train.shape, test.shape)
print('Train churn: %.4f | Test churn: %.4f' % (train['CHURN'].mean(), test['CHURN'].mean()))
train.to_csv('train.csv', index=False)
test.to_csv('test.csv', index=False)
