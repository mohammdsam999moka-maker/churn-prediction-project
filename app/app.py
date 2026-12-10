import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import MODELS_DIR
from src.data_prep import prepare_new_data

st.set_page_config(page_title="Orange Churn Prediction", layout="centered")


@st.cache_resource
def load_assets():
    model = joblib.load(MODELS_DIR / "svm_model.joblib")
    with open(MODELS_DIR / "feature_defaults.json", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


model, meta = load_assets()

st.title("Customer Churn Prediction (Orange)")
st.write("Predict whether a telecom customer is likely to churn using the winning **SVM** model.")

with st.sidebar:
    st.header("Model Info")
    st.write("**Selected model:** SVM (`rbf`, `C=0.1`, `class_weight='balanced'`)")
    st.write("**Test ROC-AUC:** 0.6699")
    st.write("**Test Recall:** 0.5817")
    st.write("**Test F1:** 0.2035")

KEY_NUMS = ["Var189", "Var73", "Var7", "Var74", "Var13", "Var144", "Var140", "Var6", "Var113", "Var81"]
KEY_CATS = ["Var193", "Var194", "Var195", "Var196"]

tab1, tab2 = st.tabs(["Single Customer", "Upload CSV"])

with tab1:
    preset_choice = st.selectbox(
        "Start values from:",
        ["Typical customer (median/mode)"] + list(meta["samples"].keys()),
    )

    if preset_choice == "Typical customer (median/mode)":
        base_values = dict(meta["defaults"])
    else:
        base_values = dict(meta["samples"][preset_choice])

    with st.form("customer_form"):
        st.subheader("Key Customer Features")
        col1, col2 = st.columns(2)
        user_values = dict(base_values)

        for i, col in enumerate(KEY_NUMS):
            target_col = col1 if i % 2 == 0 else col2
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

        st.subheader("Account / Plan Categories")
        cat_col1, cat_col2 = st.columns(2)
        for i, col in enumerate(KEY_CATS):
            target_col = cat_col1 if i % 2 == 0 else cat_col2
            options = list(meta["cat_options"].get(col, []))
            current = str(base_values[col])
            if current not in options:
                options = [current] + options
            user_values[col] = target_col.selectbox(col, options, index=options.index(current))

        submitted = st.form_submit_button("Predict Churn", type="primary")

    if submitted:
        row_df = pd.DataFrame([user_values])[meta["columns"]]
        X_ready = prepare_new_data(row_df)
        prob = float(model.predict_proba(X_ready)[0, 1])
        pred = int(model.predict(X_ready)[0])

        st.divider()
        m1, m2 = st.columns(2)
        m1.metric("Churn Probability", f"{prob * 100:.1f}%")
        m2.metric("Prediction", "Likely to Churn" if pred == 1 else "Likely to Stay")
        st.progress(min(max(prob, 0.0), 1.0))

        if pred == 1:
            st.warning("This customer is flagged as high churn risk (above the ~8% balanced SVM threshold; dataset average is 7.3%).")
        else:
            st.success("This customer is predicted to stay (below the ~8% balanced SVM threshold; dataset average is 7.3%).")

with tab2:
    st.write("Upload a CSV with cleaned customer columns (without `CHURN`) to score multiple customers.")
    sample_path = Path(__file__).resolve().parent / "sample_customers.csv"
    if sample_path.exists():
        st.download_button(
            "Download sample CSV (140 customers)",
            sample_path.read_bytes(),
            file_name="sample_customers.csv",
            mime="text/csv",
        )
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
    use_sample = st.button("Or test on built-in 140 sample customers") if sample_path.exists() else False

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
            X_batch = prepare_new_data(batch_df[meta["columns"]])
            probs = model.predict_proba(X_batch)[:, 1]
            preds = model.predict(X_batch)

            out = batch_df.copy()
            out["Churn_Probability"] = (probs * 100).round(2)
            out["Predicted_Churn"] = preds
            st.write(f"Flagged {int((preds == 1).sum())} out of {len(preds)} customers as churn risk.")
            st.dataframe(out[["Churn_Probability", "Predicted_Churn"]].head(50))
            st.download_button(
                "Download Predictions CSV",
                out.to_csv(index=False).encode("utf-8"),
                file_name="churn_predictions.csv",
                mime="text/csv",
            )
