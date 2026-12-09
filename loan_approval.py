
# -*- coding: utf-8 -*-
"""
BUS 458: Analytics - From Data to Decisions
Streamlit Interactive Deployment for loan approval checker
"""

import streamlit as st
import pickle
import pandas as pd
import sklearn 

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION & MODEL LOADING
# ---------------------------------------------------------
st.set_page_config(page_title="Approved Loan Applicant Predictor", page_icon="📄", layout="wide")

# Updated way to load for performance (Essential for GitHub/Streamlit Cloud deployment)
@st.cache_resource
def load_model():
    with open("my_model.pkl", "rb") as file:
        return pickle.load(file)

model = load_model()

st.title("Loan Applicant Scoring Dashboard")
st.write("BUS 458 Interactive Decision Tool for loans")
st.write("By: Abhirami Archana Linesh")
st.divider()

# ---------------------------------------------------------
# 2. INPUT FORM (3-COLUMN LAYOUT)
# ---------------------------------------------------------
st.subheader("Applicant Profile")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("##### Loan Details")
    requested_amount = st.number_input("Requested Loan Amount ($)", min_value=5000, max_value=700000, value=40000, step=1000)
    reason = st.selectbox("Reason for Loan", [
        "credit_card_refinancing", "cover_an_unexpected_cost", "home_improvement",
        "debt_conslidation", "major_purchase", "other"
    ])
    lender = st.selectbox("Lender", ["A", "B", "C"])

with col2:
    st.markdown("##### Employment & Income")
    employment_status = st.selectbox("Employment Status", ["full_time", "part_time", "unemployed"])
    employment_sector = st.selectbox("Employment Sector", [
        "financials", "information_technology", "health_care", "industrials", "real_estate",
        "utilities", "materials", "energy", "consumer_staples", "communication_services",
        "consumer_discretionary", "Unknown"
    ])
    monthly_income = st.number_input("Monthly Gross Income ($)", min_value=0, max_value=20000, value=5000, step=100)
    housing_payment = st.number_input("Monthly Housing Payment ($)", min_value=300, max_value=15000, value=1500, step=50)

with col3:
    st.markdown("##### Credit History")
    fico = st.slider("FICO Score", min_value=300, max_value=850, value=650, step=1)
    bankrupt = st.selectbox("Ever Bankrupt or Foreclosed?", ["No", "Yes"])

# ---------------------------------------------------------
# 3. DATA PREPROCESSING
# ---------------------------------------------------------
# Assemble the live user inputs into a 1-row DataFrame
input_data = pd.DataFrame({
    "Requested_Loan_Amount": [requested_amount],
    "FICO_score": [fico],
    "Monthly_Gross_Income": [monthly_income],
    "Monthly_Housing_Payment": [housing_payment],
    "Ever_Bankrupt_or_Foreclose": [1 if bankrupt == "Yes" else 0],
    "Reason": [reason],
    "Employment_Status": [employment_status],
    "Employment_Sector": [employment_sector],
    "Lender": [lender],
})

input_data_encoded = pd.get_dummies(input_data, columns=["Reason", "Employment_Status", "Employment_Sector", "Lender"])


# Align columns to match the exact schema the model saw during training
model_columns = model.feature_names_in_
for col in model_columns:
    if col not in input_data_encoded.columns:
        input_data_encoded[col] = 0

# Reorder columns to match training order exactly
input_data_encoded = input_data_encoded[model_columns]

# ---------------------------------------------------------
# 4. PREDICTION & BUSINESS LOGIC
# ---------------------------------------------------------
st.divider()

if st.button("Evaluate Loan Application", type="primary", use_container_width=True):
    # Get both the 0/1 prediction AND the raw probability
    prediction = model.predict(input_data_encoded)[0]
    probabilities = model.predict_proba(input_data_encoded)[0]

    
    approval_probability = probabilities[1] 
    
    # Display the calculated risk percentage 
    st.write(f"**Calculated Approval Rate:** {approval_probability*100:.1f}%")
    
    # Apply business threshold logic (overriding the rigid 50% default)
    if approval_probability >= 0.10:
        st.success("The prediction is: **Likely** to be Approved")
    else:
        st.error("The prediction is: **Unlikely** to be Approved")
