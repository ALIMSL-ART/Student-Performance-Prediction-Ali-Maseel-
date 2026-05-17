"""Reusable prediction helper for the trained student performance model."""
from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "student_performance_model.joblib"


def predict_student(input_data: dict) -> str:
    model = joblib.load(MODEL_PATH)
    input_df = pd.DataFrame([input_data])
    return model.predict(input_df)[0]


if __name__ == "__main__":
    sample = {
        "study_hours_per_day": 5.5,
        "attendance_percentage": 82,
        "previous_score": 70,
        "sleep_hours": 7,
        "internet_access": "Yes",
        "parental_education": "Bachelor",
        "extracurricular_activities": "Yes",
    }
    print("Prediction:", predict_student(sample))
