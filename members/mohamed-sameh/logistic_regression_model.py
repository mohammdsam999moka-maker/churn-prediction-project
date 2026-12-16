import sys
from pathlib import Path

import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import CV_FOLDS, RANDOM_STATE
from src.data_prep import get_smote, load_clean

X_train, X_test, y_train, y_test = load_clean()

# SMOTE is inside the pipeline, so it only runs on the training part of each fold
pipe = Pipeline([
    ("smote", get_smote()),
    ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
])

# C is the inverse of the regularization strength (small C = stronger regularization)
params = {"model__C": [0.01, 0.1, 1, 10]}

cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
grid = GridSearchCV(pipe, params, scoring="roc_auc", cv=cv, n_jobs=-1)
grid.fit(X_train, y_train)

print("Best params:", grid.best_params_)
print("Best CV ROC-AUC:", round(grid.best_score_, 4))

for p, score in zip(grid.cv_results_["params"], grid.cv_results_["mean_test_score"]):
    print(f"  {p} -> CV ROC-AUC: {score:.4f}")

# Final evaluation on the test set (once only)
y_pred = grid.predict(X_test)
y_prob = grid.predict_proba(X_test)[:, 1]

print("\nConfusion matrix:\n", confusion_matrix(y_test, y_pred))

table = pd.DataFrame([{
    "Model": "Logistic Regression",
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(y_test, y_pred, zero_division=0),
    "Recall": recall_score(y_test, y_pred),
    "F1": f1_score(y_test, y_pred),
    "ROC-AUC": roc_auc_score(y_test, y_prob),
}])
print("\n" + table.round(4).to_string(index=False))
