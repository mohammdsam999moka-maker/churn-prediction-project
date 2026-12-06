import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import RANDOM_STATE
from src.data_prep import load_clean

X_train, X_test, y_train, y_test = load_clean()

# Use a stratified 8000-row sample from train because SVM is slow on all 40k rows
X_small, _, y_small, _ = train_test_split(
    X_train, y_train, train_size=8000, stratify=y_train, random_state=RANDOM_STATE
)

cv = StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE)
svm = GridSearchCV(
    SVC(class_weight="balanced", random_state=RANDOM_STATE),
    {"kernel": ["linear", "rbf"], "C": [0.1, 1]},
    cv=cv,
    scoring="roc_auc",
    n_jobs=-1,
).fit(X_small, y_small)

print("Best params:", svm.best_params_)
print("Best CV ROC-AUC:", round(svm.best_score_, 4))

for params, mean_score in zip(svm.cv_results_["params"], svm.cv_results_["mean_test_score"]):
    print(f"  {params} -> CV ROC-AUC: {mean_score:.4f}")

# Final evaluation on test set (once only), using decision_function instead of predict_proba
model = svm.best_estimator_
y_pred = model.predict(X_test)
scores = model.decision_function(X_test)

print("\nConfusion matrix:\n", confusion_matrix(y_test, y_pred))

results = pd.DataFrame([{
    "Model": "SVM",
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(y_test, y_pred, zero_division=0),
    "Recall": recall_score(y_test, y_pred),
    "F1": f1_score(y_test, y_pred),
    "ROC-AUC": roc_auc_score(y_test, scores),
}])
print("\n" + results.round(4).to_string(index=False))
