import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler

from src.config import MODELS_DIR, PROCESSED_DIR, RANDOM_STATE, TARGET


DROP_COLS = ["Var214", "Var220", "Var222"]

HIGH_LIMIT = 100    
RARE_LIMIT = 0.01   

def learn_from_train(train):
    """Learn everything we need from the train data."""
    prep = {}

    prep["num_cols"] = train.select_dtypes(include="number").columns.tolist()
    text_cols = train.select_dtypes(exclude="number").columns.tolist()

   
    prep["low_cols"] = []
    prep["high_cols"] = []
    for col in text_cols:
        if train[col].nunique() > HIGH_LIMIT:
            prep["high_cols"].append(col)
        else:
            prep["low_cols"].append(col)

   
    prep["cats"] = {}
    for col in prep["low_cols"]:
        share = train[col].value_counts(normalize=True)
        common = share[share >= RARE_LIMIT].index.tolist()
        if len(common) < len(share):
            common.append("other")
        prep["cats"][col] = common

    
    prep["freq"] = {}
    for col in prep["high_cols"]:
        prep["freq"][col] = train[col].value_counts(normalize=True).to_dict()

    
    prep["scale_cols"] = prep["num_cols"] + [c + "_freq" for c in prep["high_cols"]]
    features = make_features(train, prep)
    prep["scaler"] = StandardScaler().fit(features[prep["scale_cols"]])

    return prep


def make_features(df, prep):
    """Turn the text columns into numbers (no scaling yet)."""
    new_cols = {}

    
    for col in prep["high_cols"]:
        new_cols[col + "_freq"] = df[col].map(prep["freq"][col]).fillna(0)

    
    for col in prep["low_cols"]:
        values = df[col].where(df[col].isin(prep["cats"][col]), "other")
        for cat in prep["cats"][col]:
            new_cols[col + "_" + str(cat)] = (values == cat).astype(int)

    numbers = df[prep["num_cols"]]
    return pd.concat([numbers, pd.DataFrame(new_cols, index=df.index)], axis=1)


def apply_prep(df, prep):
    """Use what was learned from train on any data (train, test or new customers)."""
    features = make_features(df, prep)
    features[prep["scale_cols"]] = prep["scaler"].transform(features[prep["scale_cols"]])
    return features


def load_clean(train_path=None, test_path=None, save=True):
    """Returns X_train, X_test, y_train, y_test (not balanced)."""
    train_path = train_path or PROCESSED_DIR / "train_cleaned.csv"
    test_path = test_path or PROCESSED_DIR / "test_cleaned.csv"

    train = pd.read_csv(train_path).drop(columns=DROP_COLS, errors="ignore")
    test = pd.read_csv(test_path).drop(columns=DROP_COLS, errors="ignore")

    y_train = train[TARGET]
    y_test = test[TARGET]
    train = train.drop(columns=TARGET)
    test = test.drop(columns=TARGET)

    prep = learn_from_train(train)           
    X_train = apply_prep(train, prep)
    X_test = apply_prep(test, prep)          

    if save:
        MODELS_DIR.mkdir(exist_ok=True)
        joblib.dump(prep, MODELS_DIR / "preprocessor.joblib")

    return X_train, X_test, y_train, y_test


def get_smote():
    """SMOTE object for Maram. Use it on the train data only."""
    return SMOTE(random_state=RANDOM_STATE)


def load_preprocessor():
    """Load what load_clean() saved (the app uses it for new customers)."""
    return joblib.load(MODELS_DIR / "preprocessor.joblib")


def prepare_new_data(df):
    """Prepare new customer rows (same columns as the cleaned data, without CHURN)."""
    df = df.drop(columns=DROP_COLS, errors="ignore")
    return apply_prep(df, load_preprocessor())

def prepare_new_data(df):
    """Prepare new customer rows (same columns as the cleaned data, without CHURN)."""
    df = df.drop(columns=DROP_COLS, errors="ignore")
    return apply_prep(df, load_preprocessor())
