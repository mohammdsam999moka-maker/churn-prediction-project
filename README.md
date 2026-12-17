# Customer Churn Prediction (Orange KDD Cup 2009)

Machine Learning course project (Helwan National University, Faculty of Computers and Information Technology). We build a model that predicts whether a telecom customer will churn (leave) or stay.

**Live app:** https://orange-churn-app-fdpq3a9x3yv7d6qbnmbykp.streamlit.app/ (enter the data of a customer and get the probability that he leaves; if the app is asleep, open it and wait a few seconds)

## Team

| # | Member | Git branch | Work |
|---|---|---|---|
| 1 | Mohamed Esam | `mohamed-esam` | Data understanding and the train/test split |
| 2 | Ahmed | `ahmed` | Data cleaning |
| 3 | Mohamed Sameh | `mohamed-sameh` | Encoding, scaling, SMOTE, `load_clean()`, Logistic Regression and the final notebook |
| 4 | Maram | `maram` | Naive Bayes and the final comparison |
| 5 | Jana Gamal Abdelmoaty | `jana-gamal` | Decision Tree and XGBoost |
| 6 | Martyros Gerges Megaly | `martyros-gerges` | SVM and the Streamlit app |

Each member has a folder in `members/` with a README that describes the work and the results.

## Dataset

- **Main:** Orange KDD Cup 2009, churn target (OpenML ID 1112): 50,000 rows and 230 features (192 numeric, 38 text), about 7.3% churn and about 70% missing values.
- **Backup / sandbox:** Cell2Cell (Kaggle) and IBM Telco.
- The target `CHURN` is stored as -1 / 1. We convert it to 0 / 1 (1 = churned).
- Data files are **not** stored in git. See `data/README.md`.

## Project pipeline

1. **Understand and split** (Esam): 80% train / 20% test, stratified on `CHURN`, `random_state=42`. The test set is not touched until the final evaluation.
2. **Clean** (Ahmed): remove columns with more than 95% missing values, remove duplicate rows, clip outliers with the IQR rule, fill missing values (mean for numbers, most frequent value for text). 231 columns become 78.
3. **Prepare** (Mohamed Sameh): one-hot encoding for text columns with up to 100 values, frequency encoding for the ones with more, `StandardScaler` for the numbers. The result is 220 columns. SMOTE is prepared but applied only inside the cross-validation.
4. **Models** (Jana, Maram, Martyros, Mohamed Sameh): Decision Tree, XGBoost, Naive Bayes, SVM and Logistic Regression, each tuned with `GridSearchCV` and SMOTE inside the cross-validation, and evaluated once on the test set.
5. **Compare and choose** (Maram), then the **app** (Martyros).

Everything that is learned from the data (columns to drop, outlier limits, means, encodings, scaling) is learned from the **train set only** and then applied to the test set, to avoid data leakage.

## Results (test set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| XGBoost | 0.9251 | 0.3404 | 0.0218 | 0.0410 | 0.7003 |
| SVM | 0.6657 | 0.1233 | 0.5817 | 0.2035 | 0.6699 |
| Logistic Regression | 0.9258 | 0.2778 | 0.0068 | 0.0133 | 0.6678 |
| Decision Tree | 0.8703 | 0.1459 | 0.1580 | 0.1517 | 0.6571 |
| Naive Bayes | 0.7203 | 0.0866 | 0.2943 | 0.1338 | 0.5501 |

**Best model: SVM** (`rbf` kernel, `C=0.1`, `class_weight="balanced"`). It has the highest F1 and Recall: it finds 427 of the 734 customers who left. The trade-off is a low Precision (many false alarms).

XGBoost has the highest ROC-AUC and Precision, but with the default threshold it finds only 16 of the 734 churners, so it is better for ranking customers by risk than for flagging them. Logistic Regression behaves the same way: its ROC-AUC is close to the SVM (0.6678), but it finds only 5 of the 734 churners.

### What we learned

- **Accuracy is misleading:** a model that says "nobody leaves" gets 92.7% accuracy. We use ROC-AUC, F1 and Recall.
- **The amount of SMOTE matters.** On XGBoost (5-fold CV ROC-AUC on train): 0.743 without balancing, 0.740 with `scale_pos_weight`, 0.742 with a small SMOTE (10%), 0.718 with SMOTE 30% and 0.692 with full SMOTE. The more synthetic churners SMOTE adds, the lower the ROC-AUC on this data. The project uses SMOTE inside the cross-validation, and this experiment is shown in the final notebook.

## Repository structure

```
app/          Streamlit app (app.py, train_model.py, sample_customers.csv)
data/         data folder (the files are not stored in git)
members/      one folder per member with the work and a README
models/       saved model and preprocessor used by the app
notebooks/    the final notebook (churn_project_final.ipynb)
reports/      reports and figures (empty for now)
src/          shared code (config.py, data_prep.py)
requirements.txt
CONTRIBUTING.md
```

## How to run

**The final notebook** (`notebooks/churn_project_final.ipynb`): open it in Google Colab, upload `KDDCup09_churn.csv` (Files panel) and run all the cells. It takes about 15 to 20 minutes. It goes from the raw file to the final comparison of the five models.

**The shared code** (from the project folder):

```python
from src.data_prep import load_clean, get_smote
X_train, X_test, y_train, y_test = load_clean()   # encoded and scaled, not balanced
```

It reads `data/processed/train_cleaned.csv` and `data/processed/test_cleaned.csv`.

**The app** (from the project folder):

```
pip install -r requirements.txt
streamlit run app/app.py
```

To train the app model again: `python app/train_model.py`.

## Notes

- Data files are not in git. Put the files in the folders described in `data/README.md`.
- To contribute, see `CONTRIBUTING.md`.
