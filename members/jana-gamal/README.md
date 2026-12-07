# Jana Gamal Abdelmoaty

Branch: jana-gamal

## My work
- decision_tree.ipynb: Decision Tree tuned with GridSearchCV (criterion, max_depth, min_samples_leaf), with SMOTE applied inside the cross-validation. Test results: Accuracy 0.870, Precision 0.146, Recall 0.158, F1 0.152, ROC-AUC 0.657.
- xgboost_model.py: XGBoost tuned with GridSearchCV (n_estimators, max_depth, learning_rate, scoring="roc_auc", 5-fold), with SMOTE applied inside the cross-validation, and evaluated once on the test set. It uses X_train, X_test, y_train, y_test and smote from the data processing notebook, so it runs after that notebook.
