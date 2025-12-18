import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- Load model, scaler, and features ---
model = joblib.load('churn_model.pkl')
scaler = joblib.load('scaler.pkl')
feature_names = joblib.load('feature_names.pkl')

st.set_page_config(page_title=" Telecom Churn Prediction", page_icon="", layout="wide")

# --- App Title ---
st.title(" Telecom Customer Churn Prediction App")
st.write("Predict whether a customer will **churn** (leave the telecom service) or **stay** based on their details.")

st.divider()

# --- Sidebar for user input ---
st.sidebar.header("Enter Customer Details")

# Collect user input (customize as per your dataset columns)
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
SeniorCitizen = st.sidebar.selectbox("Senior Citizen", [0, 1])
Partner = st.sidebar.selectbox("Has Partner?", ["Yes", "No"])
Dependents = st.sidebar.selectbox("Has Dependents?", ["Yes", "No"])
tenure = st.sidebar.slider("Tenure (months)", 0, 72, 12)
PhoneService = st.sidebar.selectbox("Phone Service", ["Yes", "No"])
MultipleLines = st.sidebar.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
InternetService = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
OnlineSecurity = st.sidebar.selectbox("Online Security", ["Yes", "No", "No internet service"])
OnlineBackup = st.sidebar.selectbox("Online Backup", ["Yes", "No", "No internet service"])
DeviceProtection = st.sidebar.selectbox("Device Protection", ["Yes", "No", "No internet service"])
TechSupport = st.sidebar.selectbox("Tech Support", ["Yes", "No", "No internet service"])
StreamingTV = st.sidebar.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
StreamingMovies = st.sidebar.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
Contract = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
PaperlessBilling = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"])
PaymentMethod = st.sidebar.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
MonthlyCharges = st.sidebar.number_input("Monthly Charges ($)", 0.0, 200.0, 70.0)
TotalCharges = st.sidebar.number_input("Total Charges ($)", 0.0, 10000.0, 2000.0)

# --- Encode categorical inputs ---
user_data = {
    'gender': 1 if gender == 'Male' else 0,
    'SeniorCitizen': SeniorCitizen,
    'Partner': 1 if Partner == 'Yes' else 0,
    'Dependents': 1 if Dependents == 'Yes' else 0,
    'tenure': tenure,
    'PhoneService': 1 if PhoneService == 'Yes' else 0,
    'MultipleLines': 1 if MultipleLines == 'Yes' else 0,
    'InternetService': 0 if InternetService == 'DSL' else 1 if InternetService == 'Fiber optic' else 2,
    'OnlineSecurity': 1 if OnlineSecurity == 'Yes' else 0,
    'OnlineBackup': 1 if OnlineBackup == 'Yes' else 0,
    'DeviceProtection': 1 if DeviceProtection == 'Yes' else 0,
    'TechSupport': 1 if TechSupport == 'Yes' else 0,
    'StreamingTV': 1 if StreamingTV == 'Yes' else 0,
    'StreamingMovies': 1 if StreamingMovies == 'Yes' else 0,
    'Contract': 0 if Contract == 'Month-to-month' else 1 if Contract == 'One year' else 2,
    'PaperlessBilling': 1 if PaperlessBilling == 'Yes' else 0,
    'PaymentMethod': 0 if PaymentMethod == 'Electronic check' else 1 if PaymentMethod == 'Mailed check' else 2 if PaymentMethod == 'Bank transfer (automatic)' else 3,
    'MonthlyCharges': MonthlyCharges,
    'TotalCharges': TotalCharges
}

# --- Convert input to DataFrame ---
input_df = pd.DataFrame([user_data])

# Align with training features
input_df = input_df.reindex(columns=feature_names, fill_value=0)

# --- Scale the input ---
scaled_input = scaler.transform(input_df)

# --- Predict churn ---
prediction = model.predict(scaled_input)
prob = model.predict_proba(scaled_input)[0][1]

st.divider()

# --- Display results ---
st.subheader("Prediction Result")
if prediction[0] == 1:
    st.error(f" The customer is **likely to churn**.")
else:
    st.success(f" The customer is **likely to stay**.")

st.write(f"**Churn Probability:** {prob*100:.2f}%")

st.divider()
