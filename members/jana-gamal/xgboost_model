from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix





pipe = Pipeline([("smote", smote), ("model", XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=1))])

params = {
    "model__n_estimators": [100, 300],
    "model__max_depth": [3, 5],
    "model__learning_rate": [0.03, 0.1]
}

grid = GridSearchCV(pipe, params, scoring="roc_auc", cv=5, n_jobs=-1)
grid.fit(X_train, y_train)

print(grid.best_params_)
print(grid.best_score_)








y_pred = grid.predict(X_test)
y_prob = grid.predict_proba(X_test)[:, 1]

print("XGBoost")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1       :", f1_score(y_test, y_pred))
print("ROC-AUC  :", roc_auc_score(y_test, y_prob))
print(confusion_matrix(y_test, y_pred))
