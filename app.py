
"""Flask web application for Heart Disease prediction."""

from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request


app = Flask(__name__)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "model.joblib"


FEATURE_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

NUMERIC_FIELDS = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak",
]

CATEGORICAL_FIELDS = [
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "ca",
    "thal",
]


@app.route("/", methods=["GET", "POST"])
def index():

    result = None
    error = None

    if request.method == "POST":

        if not MODEL_PATH.exists():
            error = "The trained model was not found. Please train the model first."

            return render_template(
                "index.html",
                result=result,
                error=error
            )

        try:
            patient_data = {}

            # read numeric values
            for field in NUMERIC_FIELDS:
                patient_data[field] = float(request.form[field])

            # read categorical values
            for field in CATEGORICAL_FIELDS:
                patient_data[field] = int(request.form[field])

            # create DataFrame with the same feature order used in training
            input_data = pd.DataFrame(
                [patient_data],
                columns=FEATURE_COLUMNS
            )

            # load the trained pipeline
            model = joblib.load(MODEL_PATH)

            # generate prediction
            prediction = model.predict(input_data)[0]

            if prediction == 1:
                result = {
                    "class": 1,
                    "message": "The model predicts a positive result.",
                    "status": "positive",
                }
            else:
                result = {
                    "class": 0,
                    "message": "The model predicts a negative result.",
                    "status": "negative",
                }

        except (ValueError, KeyError):
            error = "Please enter valid values in all fields."

        except Exception as e:
            error = f"Prediction error: {e}"

    return render_template(
        "index.html",
        result=result,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)
