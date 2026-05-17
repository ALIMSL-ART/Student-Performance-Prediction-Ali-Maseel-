"""Train a student performance prediction model."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "student_performance.csv"
MODEL_PATH = BASE_DIR / "models" / "student_performance_model.joblib"


def build_pipeline(model):
    numeric_features = [
        "study_hours_per_day",
        "attendance_percentage",
        "previous_score",
        "sleep_hours",
    ]
    categorical_features = [
        "internet_access",
        "parental_education",
        "extracurricular_activities",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def main():
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["result"])
    y = df["result"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }

    best_name, best_pipeline, best_accuracy = None, None, 0
    for name, model in candidates.items():
        pipeline = build_pipeline(model)
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        print(f"\n{name} Accuracy: {accuracy:.3f}")
        print(classification_report(y_test, predictions))
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, predictions))

        if accuracy > best_accuracy:
            best_name, best_pipeline, best_accuracy = name, pipeline, accuracy

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)
    print(f"\nBest model: {best_name} | Accuracy: {best_accuracy:.3f}")
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
