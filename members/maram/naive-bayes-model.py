from imblearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB

#smot
pipe = Pipeline([("smote", smote), ("clf", GaussianNB())])

grid = GridSearchCV(
    pipe,
    {"clf__var_smoothing": [1e-11, 1e-9, 1e-7, 1e-5, 1e-3, 1e-1]},
    cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
    scoring="f1", n_jobs=-1,
)
grid.fit(X_train, y_train)
print("best params:", grid.best_params_, "| CV F1:", round(grid.best_score_, 4))

pred = grid.predict(X_test)
proba = grid.predict_proba(X_test)[:, 1]
print("confusion matrix:\n", confusion_matrix(y_test, pred))
print(pd.DataFrame([{
    "Model": "Naive Bayes",
    "Accuracy": accuracy_score(y_test, pred),
    "Precision": precision_score(y_test, pred, zero_division=0),
    "Recall": recall_score(y_test, pred),
    "F1": f1_score(y_test, pred),
    "ROC-AUC": roc_auc_score(y_test, proba),
}]).round(4).to_string(index=False))
#plot
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

ConfusionMatrixDisplay.from_predictions(
    y_test, pred, display_labels=["Stayed", "Churned"],
    cmap="Blues", values_format="d", ax=axes[0])
axes[0].set_title("Confusion matrix (test set)")

RocCurveDisplay.from_predictions(
    y_test, proba, name="Naive Bayes", ax=axes[1])
axes[1].plot([0, 1], [0, 1], "k--", label="Random guess")
axes[1].set_title("ROC curve (test set)")
axes[1].legend(loc="lower right")

plt.tight_layout()
plt.show()
