# Martyros Gerges Megaly

Branch: martyros-gerges

## My work
- svm_model.py: SVM (`SVC`) model trained using `load_clean()` from `src/data_prep.py` on a stratified 8,000-row sample of the training set, tuned with `GridSearchCV` (`StratifiedKFold(3)`, `scoring="roc_auc"`, `class_weight="balanced"`), and evaluated once on the test set using `decision_function`.

## Results
- Best parameters: `kernel="rbf"`, `C=0.1`
- CV ROC-AUC scores:
  - `kernel="rbf", C=0.1` -> `0.6594`
  - `kernel="rbf", C=1` -> `0.6498`
  - `kernel="linear", C=0.1` -> `0.6423`
  - `kernel="linear", C=1` -> `0.6278`

Test set evaluation:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| SVM | 0.6657 | 0.1233 | 0.5817 | 0.2035 | 0.6699 |

Confusion matrix (test set): `[[6230, 3036], [307, 427]]`

## Why these settings were chosen
- **Stratified 8,000 sample:** Kernel SVM becomes very slow on all 40,000 rows, so taking 8,000 rows with `stratify=y_train` keeps the ~7.35% churn ratio while making GridSearch practical.
- **RBF kernel over Linear:** `rbf` beat `linear` at both `C=0.1` (`0.6594` vs `0.6423`) and `C=1` (`0.6498` vs `0.6278`) because customer churn patterns across 220 features are not linearly separable.
- **C=0.1 over C=1:** Smaller `C` adds stronger regularization (wider margin), which reduced overfitting on the 8,000-row sample and gave better CV and test ROC-AUC (`0.6699`).
- **class_weight="balanced":** Compensates for the ~7.35% churn imbalance by giving higher penalty to missed churners, raising Recall to `0.5817` (427 out of 734 churners caught) instead of predicting everyone as non-churn.
- **decision_function for ROC-AUC:** `SVC` outputs raw signed distances directly via `decision_function` without needing `probability=True` (which adds slow internal cross-validation).
