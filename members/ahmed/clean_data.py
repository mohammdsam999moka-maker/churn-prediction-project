import pandas as pd
from google.colab import files

files.upload()

train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

keep = train.columns[(train.isna().mean() <= 0.95) | (train.columns == 'CHURN')]
train = train[keep].drop_duplicates()

nums = train.select_dtypes('number').columns.drop('CHURN')
cats = train.select_dtypes(exclude='number').columns
whole = [c for c in nums if (train[c].dropna() % 1 == 0).all()]

q1, q3 = train[nums].quantile(.25), train[nums].quantile(.75)
iqr = (q3 - q1).where(lambda s: s > 0)
lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr

means = train[nums].clip(lo, hi, axis=1).mean()
modes = train[cats].mode().iloc[0]

def clean(df):
    df = df[[c for c in keep if c in df.columns]].copy()
    df[nums] = df[nums].clip(lo, hi, axis=1)
    df[nums] = df[nums].fillna(means)
    df[whole] = df[whole].round().astype(int)
    df[cats] = df[cats].fillna(modes)
    return df

clean(train).to_csv('train_cleaned.csv', index=False)
clean(test).to_csv('test_cleaned.csv', index=False)

files.download('train_cleaned.csv')
files.download('test_cleaned.csv')
