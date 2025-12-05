import streamlit as st
import numpy as np
import pickle

# Load the trained model
with open("linear_regression_model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("Annual Medical Cost Prediction App")
st.write("This app uses a Multiple Linear Regression model to predict annual medical cost.")

st.header("Enter Patient Information")

age = st.number_input("Age", min_value=0, max_value=120, value=30)

income = st.number_input("Annual Income (USD)", min_value=0.0, max_value=1_000_000.0, value=50000.0)

bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0)

smoker = st.selectbox("Smoker Status", ["Non-Smoker", "Smoker"])
Smoker_Encoded = 1 if smoker == "Smoker" else 0

risk_score = st.slider("Risk Score", min_value=0, max_value=100, value=50)

chronic_count = st.number_input("Chronic Conditions Count", min_value=0, max_value=20, value=1)

input_data = np.array([[age, income, bmi, Smoker_Encoded, risk_score, chronic_count]])

if st.button("Predict Annual Medical Cost"):
    prediction = model.predict(input_data)[0]
    st.success(f"Predicted Annual Medical Cost: ${prediction:,.2f}")
