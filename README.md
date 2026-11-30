# Customer Churn Prediction (Orange KDD Cup 2009)

Machine Learning course project. We build a model that predicts whether a telecom customer will churn (leave) or stay.

## Team
| # | Member | Git branch |
|---|--------|-----------|
| 1 | Mohamed Esam | `mohamed-esam` |
| 2 | Ahmed | `ahmed` |
| 3 | Mohamed Sameh | `mohamed-sameh` |
| 4 | Maram | `maram` |
| 5 | Jana Gamal Abdelmoaty | `jana-gamal` |
| 6 | Martyros Gerges Megaly | `martyros-gerges` |

## Dataset
- **Main:** Orange KDD Cup 2009, churn target (OpenML ID 1112): 50,000 rows, 230 features (192 numeric, 38 categorical), about 7.3% churn, about 70% missing values.
- **Backup / sandbox:** Cell2Cell (Kaggle) and IBM Telco.
- The target `CHURN` is stored as -1 / 1. Convert it to 0 / 1 first (`1 = churned`).
- Data files are **not** stored in git. See `data/README.md`.

## Project structure
```
data/raw/         original files (not committed)
data/processed/   cleaned / split data (not committed)
notebooks/        EDA, cleaning, preprocessing, models, evaluation
src/              reusable code (clean.py, preprocess.py, harness.py)
models/           saved final model (.joblib)
app/              Streamlit app (bonus)
reports/          report, figures, screenshots
```

## Setup
```bash
git clone <REPO_URL>
cd churn-prediction-project
python -m venv .venv
# Windows: .venv\Scripts\activate    Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Team rules
See `CONTRIBUTING.md` (branches, pull requests, file ownership).
Shared settings live in `src/config.py` (random seed = 42).
Everything learned from data (imputer, scaler, encoder, SMOTE) is fitted on the **training set only**, inside a sklearn / imblearn `Pipeline`. The test set is touched once, at the end.
