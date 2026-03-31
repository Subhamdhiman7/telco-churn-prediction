import streamlit as st
import pickle
import numpy as np

# Load model
model = pickle.load(open("churn_model.pkl", "rb"))

st.title("Customer Churn Prediction")

st.write("Enter customer details:")

# Inputs
tenure = st.slider("Tenure Months", 0, 72)
monthly = st.number_input("Monthly Charges")
total = st.number_input("Total Charges")
services = st.slider("Service Count", 0, 10)
avg_value = st.number_input("Avg Monthly Value")
cltv = st.number_input("CLTV")

# Prediction
if st.button("Predict"):
    input_data = np.array([[tenure, monthly, total, services, avg_value, cltv]])
    
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("⚠️ Customer likely to churn")
    else:
        st.success("✅ Customer likely to stay")