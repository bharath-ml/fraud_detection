# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf

# -----------------------------
# Load Models & Preprocessing
# -----------------------------
preprocessor = joblib.load("modelss/preprocessing_pipeline.joblib")
log_reg = joblib.load("modelss/log_reg_model.joblib")
rf = joblib.load("modelss/rf_model.joblib")
xgb = joblib.load("modelss/xgb_model_safe.joblib")
ensemble = joblib.load("modelss/ensemble_meta_model.joblib")
ann = tf.keras.models.load_model("modelss/ann_model.keras")

# Load PaySim dataset for demo fraud sampling
df = pd.read_csv(r"data\PaySim.csv")

# -----------------------------
# Streamlit Layout
# -----------------------------
st.title("🚨 PaySim Fraud Detection")
st.markdown("Check if a transaction is fraudulent or not.")

# -----------------------------
# Manual Input Form
# -----------------------------
with st.form(key="transaction_form"):
    st.subheader("Manual Transaction Input")
    step = st.number_input("Step (integer)", min_value=1, max_value=744, value=1)
    type_txn = st.selectbox("Transaction Type", ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"])
    amount = st.number_input("Transaction Amount", min_value=0.0, value=0.0, format="%.2f")
    oldbalanceOrg = st.number_input("Old Balance of Origin Account", min_value=0.0, value=0.0, format="%.2f")
    newbalanceOrig = st.number_input("New Balance of Origin Account", min_value=0.0, value=0.0, format="%.2f")
    oldbalanceDest = st.number_input("Old Balance of Destination Account", min_value=0.0, value=0.0, format="%.2f")
    newbalanceDest = st.number_input("New Balance of Destination Account", min_value=0.0, value=0.0, format="%.2f")
    
    submit_manual = st.form_submit_button(label="Check Fraud (Manual Input)")

# -----------------------------
# Button to Test Real Fraud Sample
# -----------------------------
if st.button("💣 Test Random Real Fraud Transaction"):
    fraud_sample = df[df['isFraud'] == 1].sample(1)
    st.write("**Fraud transaction sample (raw data):**")
    st.write(fraud_sample[['step','type','amount','oldbalanceOrg','newbalanceOrig','oldbalanceDest','newbalanceDest']])
    
    input_df = fraud_sample[['step','type','amount','oldbalanceOrg','newbalanceOrig','oldbalanceDest','newbalanceDest']].copy()
    
    # Add missing columns
    missing_cols = set(preprocessor.feature_names_in_) - set(input_df.columns)
    for col in missing_cols:
        input_df[col] = 0
    input_df = input_df[preprocessor.feature_names_in_]
    
    X_input = preprocessor.transform(input_df)
    
    st.subheader("Predictions for Real Fraud Transaction")
    pred_probs = []
    models = {"Logistic Regression": log_reg, "Random Forest": rf, "XGBoost": xgb, "ANN": ann}
    for name, model in models.items():
        if isinstance(model, tf.keras.Model):
            proba = model.predict(X_input, batch_size=1)[0][0]
        else:
            proba = model.predict_proba(X_input)[0][1]
        label = "Fraud" if proba >= 0.5 else "Not Fraud"
        pred_probs.append(proba)
        st.write(f"**{name}:** Probability = {proba:.4f}, Prediction = {label}")
    
    # Ensemble prediction
    X_meta = np.column_stack([pred_probs[2], pred_probs[3]])  # XGBoost + ANN
    ensemble_proba = ensemble.predict_proba(X_meta)[0][1]
    ensemble_label = "Fraud" if ensemble_proba >= 0.5 else "Not Fraud"
    st.subheader(f"Ensemble Prediction: Probability = {ensemble_proba:.4f}, Prediction = {ensemble_label}")

# -----------------------------
# Manual input prediction logic
# -----------------------------
if submit_manual:
    input_df = pd.DataFrame({
        "step": [step],
        "type": [type_txn],
        "amount": [amount],
        "oldbalanceOrg": [oldbalanceOrg],
        "newbalanceOrig": [newbalanceOrig],
        "oldbalanceDest": [oldbalanceDest],
        "newbalanceDest": [newbalanceDest]
    })
    
    # Add missing columns
    missing_cols = set(preprocessor.feature_names_in_) - set(input_df.columns)
    for col in missing_cols:
        input_df[col] = 0
    input_df = input_df[preprocessor.feature_names_in_]
    
    X_input = preprocessor.transform(input_df)
    
    st.subheader("Predictions for Manual Transaction Input")
    pred_probs = []
    models = {"Logistic Regression": log_reg, "Random Forest": rf, "XGBoost": xgb, "ANN": ann}
    for name, model in models.items():
        if isinstance(model, tf.keras.Model):
            proba = model.predict(X_input, batch_size=1)[0][0]
        else:
            proba = model.predict_proba(X_input)[0][1]
        label = "Fraud" if proba >= 0.5 else "Not Fraud"
        pred_probs.append(proba)
        st.write(f"**{name}:** Probability = {proba:.4f}, Prediction = {label}")
    
    # Ensemble prediction
    X_meta = np.column_stack([pred_probs[2], pred_probs[3]])
    ensemble_proba = ensemble.predict_proba(X_meta)[0][1]
    ensemble_label = "Fraud" if ensemble_proba >= 0.5 else "Not Fraud"
    st.subheader(f"Ensemble Prediction: Probability = {ensemble_proba:.4f}, Prediction = {ensemble_label}")

