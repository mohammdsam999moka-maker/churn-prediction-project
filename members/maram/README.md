# Maram

Branch: maram

## My work
compare.py: builds the comparison table and the bar chart of the five models.
- naive_bayes_model.py: Naive Bayes (GaussianNB) tuned with GridSearchCV on var_smoothing, with SMOTE applied inside the cross-validation (StratifiedKFold(5), scoring="f1"). It prints the test metrics, the confusion matrix and plots the confusion matrix and the ROC curve.
- The final comparison (in the final notebook): a table and a bar chart of the four models on the test set, and the recommendation of the best model.

## Results
- Best parameter: var_smoothing = 0.001 (CV F1 = 0.1573).
- Test set evaluation:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Naive Bayes | 0.7203 | 0.0866 | 0.2943 | 0.1338 | 0.5501 |

- Confusion matrix (test set): [[6987, 2279], [518, 216]]
- Final comparison (test set):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| XGBoost | 0.9251 | 0.3404 | 0.0218 | 0.0410 | 0.7003 |
| SVM | 0.6657 | 0.1233 | 0.5817 | 0.2035 | 0.6699 |
| Logistic Regression | 0.9258 | 0.2778 | 0.0068 | 0.0133 | 0.6678 |
| Decision Tree | 0.8703 | 0.1459 | 0.1580 | 0.1517 | 0.6571 |
| Naive Bayes | 0.7203 | 0.0866 | 0.2943 | 0.1338 | 0.5501 |

## Why these choices
- Best model: SVM. It has the highest F1 and Recall, so it finds the most churners (427 of 734).
- XGBoost has the highest ROC-AUC and Precision, but with the default threshold it finds only 16 of the 734 churners, so it is not useful for catching them as it is.
- Logistic Regression behaves like XGBoost: its ROC-AUC is close to the SVM, but it finds only 5 of the 734 churners.
- The trade-off of the SVM is a low Precision (many false alarms).
- Naive Bayes has the lowest ROC-AUC, because it assumes independent columns and this data has many 0/1 columns.
- SMOTE is inside the cross-validation, so the synthetic rows never reach the validation folds.
