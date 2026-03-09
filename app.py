import streamlit as st
import numpy as np
import pickle

# Load model and preprocessing tools
model = pickle.load(open("student_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
poly = pickle.load(open("poly.pkl", "rb"))

st.title("🎓 Student Performance Prediction")

st.write("Enter student details to predict final score")

# User inputs
gender = st.selectbox("Gender", ["Male", "Female"])
parental_education = st.selectbox("Parental Education", ["High School", "Degree", "PG"])
study_hours = st.slider("Study Hours", 0, 10, 4)
attendance = st.slider("Attendance (%)", 40, 100, 80)
internet_access = st.selectbox("Internet Access", ["Yes", "No"])
extra_classes = st.selectbox("Extra Classes", ["Yes", "No"])
previous_score = st.slider("Previous Score", 0, 100, 60)

# Encoding inputs
gender = 1 if gender == "Male" else 0

education_map = {
    "High School":0,
    "Degree":1,
    "PG":2
}
parental_education = education_map[parental_education]

internet_access = 1 if internet_access == "Yes" else 0
extra_classes = 1 if extra_classes == "Yes" else 0

# Create feature array
features = np.array([[gender,
                      parental_education,
                      study_hours,
                      attendance,
                      internet_access,
                      extra_classes,
                      previous_score]])

# Apply preprocessing
features = scaler.transform(features)
features = poly.transform(features)

# Prediction button
if st.button("Predict Score"):

    prediction = model.predict(features)

    st.success(f"Predicted Final Score: {prediction[0]:.2f}")