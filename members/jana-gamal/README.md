# Jana Gamal Abdelmoaty

Branch: jana-gamal

## My work
- decision_tree.ipynb: Decision Tree tuned with GridSearchCV (criterion, max_depth, min_samples_leaf), with SMOTE applied inside the cross-validation.
- xgboost_model.py: XGBoost tuned with GridSearchCV (n_estimators, max_depth, learning_rate), with SMOTE applied inside the cross-validation. Both use scoring="roc_auc" with 5 folds and are evaluated once on the test set.

## Results
- Decision Tree: best parameters criterion="gini", max_depth=8, min_samples_leaf=20 (CV ROC-AUC 0.6554).
- XGBoost: best parameters n_estimators=300, max_depth=5, learning_rate=0.1 (CV ROC-AUC 0.7133).
- Test set evaluation:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Decision Tree | 0.8703 | 0.1459 | 0.1580 | 0.1517 | 0.6571 |
| XGBoost | 0.9251 | 0.3404 | 0.0218 | 0.0410 | 0.7003 |

- Confusion matrix (test set): Decision Tree [[8587, 679], [618, 116]], XGBoost [[9235, 31], [718, 16]]

## Why these choices
- SMOTE is inside a Pipeline, so it runs only on the training part of each fold and the validation folds stay real customers.
- scoring="roc_auc" because the classes are imbalanced and accuracy is misleading.
- XGBoost is a stronger version of the tree: it builds many small trees, each one correcting the errors of the previous ones. It has the best ROC-AUC of all the models.
- With the default threshold of 0.5, XGBoost finds only 16 of the 734 churners (Recall 0.0218). It ranks the customers well, but it does not flag many of them.
