# Import required libraries
import streamlit as st
import joblib
import pandas as pd

# Load the trained model
model = joblib.load("heart_model.pkl")

# Title of the app
st.title("❤️ Heart Disease Prediction")

st.write("Enter the patient's details below:")

# User inputs
age = st.number_input("Age", min_value=1, max_value=120, value=30)
sex = st.selectbox("Gender", ["Female", "Male"])
cp = st.number_input("Chest Pain Type (0-3)", min_value=0, max_value=3, value=0)
trestbps = st.number_input("Resting Blood Pressure", value=120)
chol = st.number_input("Cholesterol", value=200)
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
restecg = st.number_input("ECG Result (0-2)", min_value=0, max_value=2, value=0)
thalach = st.number_input("Maximum Heart Rate", value=150)
exang = st.selectbox("Exercise Induced Angina", [0, 1])
oldpeak = st.number_input("Old Peak", value=1.0)
slope = st.number_input("Slope (0-2)", min_value=0, max_value=2, value=0)
ca = st.number_input("Major Vessels (0-4)", min_value=0, max_value=4, value=0)
thal = st.number_input("Thal (0-3)", min_value=0, max_value=3, value=0)

# Convert gender to numeric
if sex == "Male":
    sex = 1
else:
    sex = 0

# Predict button
if st.button("Predict"):

    # Create a DataFrame with user input
    input_data = pd.DataFrame([[age, sex, cp, trestbps, chol, fbs,
                                restecg, thalach, exang, oldpeak,
                                slope, ca, thal]],
                              columns=["age", "sex", "cp", "trestbps",
                                       "chol", "fbs", "restecg",
                                       "thalach", "exang", "oldpeak",
                                       "slope", "ca", "thal"])

    # Make prediction
    prediction = model.predict(input_data)

    # Display result
    if prediction[0] == 1:
        st.error("⚠ High Risk of Heart Disease")
    else:
        st.success("❤️ =Low Risk of Heart Disease")=========