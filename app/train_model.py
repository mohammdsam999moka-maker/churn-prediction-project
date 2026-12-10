import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import MODELS_DIR, PROCESSED_DIR, RANDOM_STATE, TARGET
from src.data_prep import DROP_COLS, load_clean

# Load and preprocess train/test (also saves models/preprocessor.joblib)
X_train, X_test, y_train, y_test = load_clean(save=True)

# Best model from comparison: SVM (kernel="rbf", C=0.1, class_weight="balanced")
# Train on the same 8000-row stratified sample with probability=True so the app can show probabilities
X_small, _, y_small, _ = train_test_split(
    X_train, y_train, train_size=8000, stratify=y_train, random_state=RANDOM_STATE
)

model = SVC(
    kernel="rbf",
    C=0.1,
    class_weight="balanced",
    probability=True,
    random_state=RANDOM_STATE,
)
model.fit(X_small, y_small)

probs = model.predict_proba(X_test)[:, 1]
print("Test ROC-AUC (predict_proba):", round(roc_auc_score(y_test, probs), 4))

MODELS_DIR.mkdir(exist_ok=True)
joblib.dump(model, MODELS_DIR / "svm_model.joblib", compress=3)

# Save default values and input metadata from train_cleaned.csv for the Streamlit form
train_raw = pd.read_csv(PROCESSED_DIR / "train_cleaned.csv").drop(
    columns=[TARGET] + DROP_COLS, errors="ignore"
)
test_raw = pd.read_csv(PROCESSED_DIR / "test_cleaned.csv").drop(
    columns=DROP_COLS, errors="ignore"
)

defaults = {}
num_ranges = {}
cat_options = {}

for col in train_raw.columns:
    if pd.api.types.is_numeric_dtype(train_raw[col]):
        med = float(train_raw[col].median())
        defaults[col] = int(round(med)) if pd.api.types.is_integer_dtype(train_raw[col]) else round(med, 4)
        num_ranges[col] = {
            "min": float(train_raw[col].min()),
            "max": float(train_raw[col].max()),
            "is_int": bool(pd.api.types.is_integer_dtype(train_raw[col])),
        }
    else:
        defaults[col] = str(train_raw[col].mode().iloc[0])
        cat_options[col] = train_raw[col].value_counts().head(15).index.astype(str).tolist()

# Two real test examples (1 clearly stayed, 1 clearly churned) for quick testing in the app
stayed_idx = int(probs[y_test == 0].argsort()[len(probs[y_test == 0]) // 10])
churned_idx = int(probs[y_test == 1].argsort()[-5])
stayed_row = test_raw[test_raw[TARGET] == 0].drop(columns=TARGET).iloc[stayed_idx].to_dict()
churned_row = test_raw[test_raw[TARGET] == 1].drop(columns=TARGET).iloc[churned_idx].to_dict()

meta = {
    "columns": train_raw.columns.tolist(),
    "defaults": defaults,
    "num_ranges": num_ranges,
    "cat_options": cat_options,
    "samples": {
        "Stayed customer (example)": {k: (v if isinstance(v, (int, float)) else str(v)) for k, v in stayed_row.items()},
        "Churned customer (example)": {k: (v if isinstance(v, (int, float)) else str(v)) for k, v in churned_row.items()},
    },
}

with open(MODELS_DIR / "feature_defaults.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

for p in sorted(MODELS_DIR.iterdir()):
    if p.is_file():
        print(f"Saved {p.name}: {p.stat().st_size / 1024:.1f} KB")
