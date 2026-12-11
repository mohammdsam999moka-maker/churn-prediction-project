# Martyros Gerges Megaly

Branch: martyros-gerges

## My work
Test set evaluation:

- svm_model.py: SVM (`SVC`) model trained using `load_clean()` from `src/data_prep.py` on a stratified 8,000-row sample of the training set, tuned with `GridSearchCV` (`StratifiedKFold(3)`, `scoring="roc_auc"`, `class_weight="balanced"`), and evaluated once on the test set using `decision_function`.
- app/app.py, app/train_model.py and app/sample_customers.csv: a Streamlit web app that uses the final SVM to give the churn probability of a customer. It has two tabs: one customer (14 inputs, with a typical, a stayed and a churned example to start from) and an upload of a CSV file to score many customers. train_model.py trains the final SVM with probability=True (same settings: rbf, C=0.1, class_weight="balanced", the same 8,000-row sample) and saves the model, the preprocessor and the default values in models/.
## Results
- Best parameters: `kernel="rbf"`, `C=0.1`
- CV ROC-AUC scores:
  - `kernel="rbf"`, `C=0.1` -> 0.6594
  - `kernel="rbf"`, `C=1` -> 0.6498
  - `kernel="linear"`, `C=0.1` -> 0.6423
  - `kernel="linear"`, `C=1` -> 0.6278

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| SVM | 0.6657 | 0.1233 | 0.5817 | 0.2035 | 0.6699 |

Confusion matrix (test set): `[[6230, 3036], [307, 427]]`

 - App model: test ROC-AUC 0.6698 using predict_proba. A customer is flagged as a churn risk when the probability is 8.0% or more (about 35% of the test customers are flagged, and 12% of them really leave).

## Why these settings were chosen
- **Stratified 8,000 sample:** Kernel SVM becomes very slow on all 40,000 rows, so taking 8,000 rows with `stratify=y_train` keeps the ~7.35% churn ratio while making GridSearch practical. The final model was also trained on this sample only.
- **RBF kernel over linear:** `rbf` had a higher CV ROC-AUC than `linear` at both `C=0.1` (0.6594 vs 0.6423) and `C=1` (0.6498 vs 0.6278). The difference is small, since the search used only 8,000 rows and 3 folds.
- **C=0.1 over C=1:** `C=0.1` had a higher CV ROC-AUC than `C=1` for both kernels. Test metrics were computed only for the selected model (`kernel="rbf"`, `C=0.1`).
- **class_weight="balanced":** Compensates for the ~7.35% churn imbalance by giving a higher penalty to missed churners, which gives a Recall of 0.5817 (427 out of 734 churners caught) instead of predicting everyone as non-churn.
- **decision_function for ROC-AUC:** `SVC` outputs raw signed distances directly via `decision_function` without needing `probability=True` (which adds slow internal cross-validation).
