import streamlit as st
import numpy as np
import pickle

# Load model
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.title("Customer Churn Prediction")

st.write("Enter details:")

tenure = st.number_input("Tenure")
monthly = st.number_input("Monthly Charges")
total = st.number_input("Total Charges")

if st.button("Predict"):

    data = np.array([[tenure, monthly, total]])
    data = scaler.transform(data)

    result = model.predict(data)

    if result[0] == 1:
        st.error("Customer will churn")
    else:
        st.success("Customer will stay")