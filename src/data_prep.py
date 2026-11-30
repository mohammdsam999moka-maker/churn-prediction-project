"""
src/data_prep.py  --  shared data preparation for the churn project.

Everything here is FIT ON TRAIN ONLY, then applied to test.

Usage (anyone on the team):
    from src.data_prep import load_clean
    X_train, X_test, y_train, y_test = load_clean()

Usage (Maram, for balancing):
    from src.data_prep import get_smote
    X_res, y_res = get_smote().fit_resample(X_train, y_train)   # train ONLY
"""
from pathlib import Path

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ----------------------------------------------------------------- settings
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

TARGET = "CHURN"
RANDOM_STATE = 42
HIGH_CARD_THRESHOLD = 100   # more than this many distinct values -> frequency encoding
MIN_FREQUENCY = 0.01        # one-hot categories rarer than 1% are grouped as "infrequent"

# These columns carry EXACTLY the same information as another column
# (1-to-1 mapping of values, checked on train), so we keep one of each group:
#   Var200 == Var214      Var198 == Var220 == Var222
REDUNDANT_COLS = ["Var214", "Var220", "Var222"]


# ------------------------------------------------------ frequency encoding
class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replace each category by how often it appears in the data it was fit on.
    Unseen categories (only in test) get 0. Does not use the target at all."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.columns_ = list(X.columns)
        self.freq_ = {c: X[c].value_counts(normalize=True) for c in self.columns_}
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = {c: X[c].map(self.freq_[c]).fillna(0.0).astype(float) for c in self.columns_}
        return pd.DataFrame(out, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return [f"{c}_freq" for c in self.columns_]


# ------------------------------------------------------------ preprocessing
def split_columns(df):
    """Decide which columns are numeric / low-cardinality text / high-cardinality text.
    Called on the TRAIN set only."""
    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()
    high = [c for c in cat_cols if df[c].nunique() > HIGH_CARD_THRESHOLD]
    low = [c for c in cat_cols if c not in high]
    return num_cols, low, high


def build_preprocessor(num_cols, low_cat, high_cat):
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("low", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                  min_frequency=MIN_FREQUENCY,
                                  sparse_output=False), low_cat),
            ("high", Pipeline([("freq", FrequencyEncoder()),
                               ("scale", StandardScaler())]), high_cat),
        ],
        verbose_feature_names_out=False,
    )
    pre.set_output(transform="pandas")
    return pre


# -------------------------------------------------------------- public API
def load_clean(train_path=None, test_path=None, save_preprocessor=True):
    """Return X_train, X_test, y_train, y_test  (encoded + scaled, NOT balanced)."""
    train_path = Path(train_path or DATA_DIR / "train_cleaned.csv")
    test_path = Path(test_path or DATA_DIR / "test_cleaned.csv")

    train = pd.read_csv(train_path).drop(columns=REDUNDANT_COLS, errors="ignore")
    test = pd.read_csv(test_path).drop(columns=REDUNDANT_COLS, errors="ignore")

    y_train = train.pop(TARGET).reset_index(drop=True)
    y_test = test.pop(TARGET).reset_index(drop=True)

    num_cols, low_cat, high_cat = split_columns(train)   # decided from train only
    pre = build_preprocessor(num_cols, low_cat, high_cat)

    X_train = pre.fit_transform(train).reset_index(drop=True)   # fit on train
    X_test = pre.transform(test[train.columns]).reset_index(drop=True)  # only transform

    if save_preprocessor:               # the app needs this to process new customers
        MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump(pre, MODEL_DIR / "preprocessor.joblib")

    return X_train, X_test, y_train, y_test


def get_smote(sampling_strategy="auto", k_neighbors=5):
    """SMOTE object for Maram. Apply it to the TRAIN set only, never to test."""
    return SMOTE(sampling_strategy=sampling_strategy,
                 k_neighbors=k_neighbors,
                 random_state=RANDOM_STATE)


def load_preprocessor():
    """Load the fitted preprocessor saved by load_clean()."""
    return joblib.load(MODEL_DIR / "preprocessor.joblib")
