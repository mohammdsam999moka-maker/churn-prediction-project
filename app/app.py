import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent
MODELS_DIR = ROOT / "models" if (ROOT / "models" / "svm_model.joblib").exists() else BASE_DIR
if (ROOT / "src").exists():
    sys.path.insert(0, str(ROOT))

st.set_page_config(
    page_title="Orange Churn Prediction",
    page_icon="📶",
    layout="wide",
)

st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #ff7900 0%, #e05a00 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1rem;
    }
    .hero-box h1 {
        margin: 0;
        font-size: 1.85rem;
        color: white;
    }
    .hero-box p {
        margin: 0.35rem 0 0 0;
        font-size: 0.98rem;
        opacity: 0.95;
    }
    .risk-card-high {
        border-left: 6px solid #ef4444;
        background: rgba(239, 68, 68, 0.10);
        padding: 1rem 1.2rem;
        border-radius: 10px;
        margin-top: 0.5rem;
    }
    .risk-card-low {
        border-left: 6px solid #22c55e;
        background: rgba(34, 197, 94, 0.10);
        padding: 1rem 1.2rem;
        border-radius: 10px;
        margin-top: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _fallback_prepare(df, prep):
    df = df.drop(columns=["Var214", "Var220", "Var222"], errors="ignore")
    new_cols = {}
    for col in prep["high_cols"]:
        new_cols[col + "_freq"] = df[col].map(prep["freq"][col]).fillna(0)
    for col in prep["low_cols"]:
        values = df[col].where(df[col].isin(prep["cats"][col]), "other")
        for cat in prep["cats"][col]:
            new_cols[col + "_" + str(cat)] = (values == cat).astype(int)
    features = pd.concat([df[prep["num_cols"]], pd.DataFrame(new_cols, index=df.index)], axis=1)
    features[prep["scale_cols"]] = prep["scaler"].transform(features[prep["scale_cols"]])
    return features


@st.cache_resource
def load_assets():
    model = joblib.load(MODELS_DIR / "svm_model.joblib")
    prep = joblib.load(MODELS_DIR / "preprocessor.joblib")
    with open(MODELS_DIR / "feature_defaults.json", encoding="utf-8") as f:
        meta = json.load(f)
    return model, prep, meta


def prepare_inputs(df, prep):
    try:
        from src.data_prep import prepare_new_data
        return prepare_new_data(df)
    except Exception:
        return _fallback_prepare(df, prep)


model, prep, meta = load_assets()

st.markdown(
    """
    <div class="hero-box">
        <h1>📶 Orange Telecom — Customer Churn Prediction</h1>
        <p>Interactive churn risk scoring powered by our winning <b>SVM (RBF, C=0.1)</b> model trained on the KDD Cup 2009 dataset.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Selected Model", "SVM (RBF)", "C=0.1 | Balanced")
k2.metric("Test Recall", "58.2%", "427 / 734 churners caught")
k3.metric("Test ROC-AUC", "0.6699", "vs 0.50 random")
k4.metric("Dataset Baseline", "7.34%", "50,000 customers")

with st.sidebar:
    st.header("About the Model")
    st.write("**Algorithm:** Support Vector Machine (`SVC`)")
    st.write("**Kernel / C:** `rbf`, `C = 0.1`")
    st.write("**Imbalance Handling:** `class_weight='balanced'`")
    st.write("**Features Used:** 220 engineered features from 74 cleaned columns")
    st.divider()
    st.caption("Helwan National University — ML Course Project (Orange KDD Cup 2009)")

KEY_NUMS = ["Var189", "Var73", "Var7", "Var74", "Var13", "Var144", "Var140", "Var6", "Var113", "Var81"]
KEY_CATS = ["Var193", "Var194", "Var195", "Var196"]

tab1, tab2, tab3 = st.tabs(["Single Customer", "Batch Scoring (CSV)", "Model Comparison"])

with tab1:
    preset_choice = st.radio(
        "Load starting customer profile:",
        ["Typical customer (median/mode)"] + list(meta["samples"].keys()),
        horizontal=True,
    )

    if preset_choice == "Typical customer (median/mode)":
        base_values = dict(meta["defaults"])
    else:
        base_values = dict(meta["samples"][preset_choice])

    with st.form("customer_form"):
        left_panel, right_panel = st.columns([3, 2])
        user_values = dict(base_values)

        with left_panel:
            with st.container(border=True):
                st.subheader("Key Numeric Usage Signals")
                c1, c2 = st.columns(2)
                for i, col in enumerate(KEY_NUMS):
                    target_col = c1 if i % 2 == 0 else c2
                    info = meta["num_ranges"][col]
                    val = base_values[col]
                    if info["is_int"]:
                        user_values[col] = target_col.number_input(
                            col,
                            min_value=int(info["min"]),
                            max_value=int(info["max"]),
                            value=int(round(val)),
                            step=1,
                        )
                    else:
                        user_values[col] = target_col.number_input(
                            col,
                            min_value=float(info["min"]),
                            max_value=float(info["max"]),
                            value=float(val),
                        )

        with right_panel:
            with st.container(border=True):
                st.subheader("Account & Plan Categories")
                for col in KEY_CATS:
                    options = list(meta["cat_options"].get(col, []))
                    current = str(base_values[col])
                    if current not in options:
                        options = [current] + options
                    user_values[col] = st.selectbox(col, options, index=options.index(current))
                st.caption("Remaining 60+ low-impact features stay at typical training baseline values.")

        submitted = st.form_submit_button("Predict Churn Risk", type="primary", use_container_width=True)

    if submitted:
        row_df = pd.DataFrame([user_values])[meta["columns"]]
        X_ready = prepare_inputs(row_df, prep)
        prob = float(model.predict_proba(X_ready)[0, 1])
        pred = int(model.predict(X_ready)[0])

        st.subheader("Prediction Result")
        r1, r2, r3 = st.columns(3)
        r1.metric("Churn Probability", f"{prob * 100:.1f}%")
        r2.metric("Prediction", "Likely to Churn" if pred == 1 else "Likely to Stay")
        r3.metric("SVM Decision Threshold", "~8.0%", "Dataset avg: 7.3%")

        st.progress(min(max(prob, 0.0), 1.0))

        if pred == 1:
            st.markdown(
                f"""
                <div class="risk-card-high">
                    <b>High Churn Risk ({prob * 100:.1f}%)</b><br>
                    This customer exceeds the balanced SVM threshold (~8.0%). Recommended action: proactive retention offer or follow-up call.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="risk-card-low">
                    <b>Low Churn Risk ({prob * 100:.1f}%)</b><br>
                    This customer is below the balanced SVM threshold (~8.0%) and is predicted to stay.
                </div>
                """,
                unsafe_allow_html=True,
            )

with tab2:
    st.write("Score a batch of customers from a CSV file (cleaned columns without `CHURN`).")
    sample_path = BASE_DIR / "sample_customers.csv"

    b1, b2 = st.columns([1, 2])
    with b1:
        use_sample = st.button("Test on 140 Sample Customers", type="primary", use_container_width=True) if sample_path.exists() else False
        if sample_path.exists():
            st.download_button(
                "Download Sample CSV (140 rows)",
                sample_path.read_bytes(),
                file_name="sample_customers.csv",
                mime="text/csv",
                use_container_width=True,
            )
    with b2:
        uploaded = st.file_uploader("Or upload your own CSV file", type=["csv"])

    batch_df = None
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
    elif use_sample:
        batch_df = pd.read_csv(sample_path)

    if batch_df is not None:
        missing_cols = [c for c in meta["columns"] if c not in batch_df.columns]
        if missing_cols:
            st.error(f"Missing required columns: {missing_cols[:5]} ...")
        else:
            X_batch = prepare_inputs(batch_df[meta["columns"]], prep)
            probs = model.predict_proba(X_batch)[:, 1]
            preds = model.predict(X_batch)

            out = batch_df.copy()
            out["Churn_Probability"] = (probs * 100).round(2)
            out["Risk_Label"] = ["High Risk" if p == 1 else "Stay" for p in preds]

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Customers", len(preds))
            m2.metric("Flagged High Risk", int((preds == 1).sum()))
            m3.metric("Predicted Stay", int((preds == 0).sum()))
            m4.metric("Avg Churn Prob", f"{probs.mean() * 100:.1f}%")

            st.dataframe(
                out[["Churn_Probability", "Risk_Label"] + KEY_NUMS[:5]].head(50),
                column_config={
                    "Churn_Probability": st.column_config.ProgressColumn(
                        "Churn Probability (%)",
                        min_value=0,
                        max_value=40,
                        format="%.1f%%",
                    )
                },
                use_container_width=True,
            )
            st.download_button(
                "Download Full Predictions CSV",
                out.to_csv(index=False).encode("utf-8"),
                file_name="churn_predictions.csv",
                mime="text/csv",
            )

with tab3:
    st.subheader("Final 5-Model Comparison (Test Set — 10,000 Customers)")
    comp_df = pd.DataFrame([
        {"Model": "XGBoost", "Accuracy": 0.9251, "Precision": 0.3404, "Recall": 0.0218, "F1": 0.0410, "ROC-AUC": 0.7003},
        {"Model": "SVM (Winner)", "Accuracy": 0.6657, "Precision": 0.1233, "Recall": 0.5817, "F1": 0.2035, "ROC-AUC": 0.6699},
        {"Model": "Logistic Regression", "Accuracy": 0.9258, "Precision": 0.2778, "Recall": 0.0068, "F1": 0.0133, "ROC-AUC": 0.6678},
        {"Model": "Decision Tree", "Accuracy": 0.8703, "Precision": 0.1459, "Recall": 0.1580, "F1": 0.1517, "ROC-AUC": 0.6571},
        {"Model": "Naive Bayes", "Accuracy": 0.7203, "Precision": 0.0866, "Recall": 0.2943, "F1": 0.1338, "ROC-AUC": 0.5501},
    ])
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.bar_chart(comp_df.set_index("Model")[["Recall", "F1", "ROC-AUC"]])

    st.info(
        "**Why SVM won:** With only 7.34% churn in the dataset, Accuracy is misleading. "
        "SVM achieved the highest **F1 (0.2035)** and **Recall (0.5817)**, catching **427 out of 734** actual churners "
        "(compared to 16/734 for XGBoost and 5/734 for Logistic Regression at the default threshold)."
    )
