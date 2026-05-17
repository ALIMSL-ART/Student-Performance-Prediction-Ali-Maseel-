"""Streamlit app for student performance prediction."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "student_performance_model.joblib"

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓")
st.title("🎓 Student Performance Prediction")
st.write("Enter student details to predict whether the student is likely to pass or fail.")

if not MODEL_PATH.exists():
    st.warning("Model file not found. Run `python src/train.py` first.")
    st.stop()

model = joblib.load(MODEL_PATH)

study_hours = st.slider("Study Hours Per Day", 0.0, 10.0, 4.0, 0.5)
attendance = st.slider("Attendance Percentage", 0, 100, 75)
previous_score = st.slider("Previous Exam Score", 0, 100, 60)
sleep_hours = st.slider("Sleep Hours", 3.0, 10.0, 7.0, 0.5)
internet_access = st.selectbox("Internet Access", ["Yes", "No"])
parental_education = st.selectbox("Parental Education", ["High School", "Bachelor", "Master", "Other"])
activities = st.selectbox("Extracurricular Activities", ["Yes", "No"])

if st.button("Predict Result"):
    input_df = pd.DataFrame([
        {
            "study_hours_per_day": study_hours,
            "attendance_percentage": attendance,
            "previous_score": previous_score,
            "sleep_hours": sleep_hours,
            "internet_access": internet_access,
            "parental_education": parental_education,
            "extracurricular_activities": activities,
        }
    ])
    prediction = model.predict(input_df)[0]
    st.success(f"Predicted Result: {prediction}")
