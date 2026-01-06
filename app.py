import streamlit as st
import pandas as pd
import joblib

# -----------------------------------
# Load saved artifacts
# -----------------------------------
model = joblib.load("models/lgbm_claim_model.pkl")
scaler = joblib.load("models/scaler.pkl")
features = joblib.load("models/features.pkl")

st.set_page_config(page_title="Car Insurance Claim Predictor", layout="centered")

st.title("🚗 Car Insurance Claim Prediction")
st.write("Manually enter customer details to predict claim probability.")

# -----------------------------------
# Manual Input Fields
# (Example – adjust names to match your dataset)
# -----------------------------------
st.subheader("Customer & Vehicle Details")

age = st.number_input("Customer Age", min_value=18, max_value=100, value=30)
annual_premium = st.number_input("Annual Premium", min_value=0.0, value=15000.0)
vintage = st.number_input("Vintage (Days with Company)", min_value=0, value=200)
vehicle_age = st.selectbox("Vehicle Age", options=[0, 1, 2])
vehicle_damage = st.selectbox("Vehicle Damage (0 = No, 1 = Yes)", options=[0, 1])
policy_sales_channel = st.number_input("Policy Sales Channel", min_value=1, value=26)
region_code = st.number_input("Region Code", min_value=1, value=28)
previously_insured = st.selectbox("Previously Insured (0/1)", options=[0, 1])
gender = st.selectbox("Gender (0 = Female, 1 = Male)", options=[0, 1])

# -----------------------------------
# Create input dataframe
# IMPORTANT: feature names MUST match training
# -----------------------------------
input_data = {
    "Age": age,
    "Annual_Premium": annual_premium,
    "Vintage": vintage,
    "Vehicle_Age": vehicle_age,
    "Vehicle_Damage": vehicle_damage,
    "Policy_Sales_Channel": policy_sales_channel,
    "Region_Code": region_code,
    "Previously_Insured": previously_insured,
    "Gender": gender
}

# Fill missing features with 0
for col in features:
    if col not in input_data:
        input_data[col] = 0

input_df = pd.DataFrame([input_data])[features]

# -----------------------------------
# Prediction
# -----------------------------------
if st.button("🔮 Predict Claim Probability"):
    input_df[features] = scaler.transform(input_df)
    claim_prob = model.predict_proba(input_df)[0][1]

    st.subheader("Prediction Result")
    st.metric("Claim Probability", f"{claim_prob:.2%}")

    threshold = 0.30
    decision = "Claim Likely 🚨" if claim_prob >= threshold else "Claim Unlikely ✅"
    st.write(f"### Decision: **{decision}**")
