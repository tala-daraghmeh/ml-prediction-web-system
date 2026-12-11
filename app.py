"""Flask interface that remains usable before a model is configured."""
from pathlib import Path
import joblib
from flask import Flask, render_template

app = Flask(__name__)
MODEL_PATH = Path(__file__).resolve().parent / "models" / "model.joblib"

@app.route("/", methods=["GET", "POST"])
def index():
    model_available = MODEL_PATH.exists()
    message = ("Model is not configured yet. Select a dataset, train and save a model, "
               "then define the matching input form before enabling predictions.")
    model = None
    if model_available:
        try:
            model = joblib.load(MODEL_PATH)
            message = "A model is present, but the dataset-specific input form still needs configuration."
        except Exception:
            model_available = False
            message = "The model file could not be loaded. Retrain the model before using predictions."
    return render_template("index.html", model_available=model_available, message=message)

if __name__ == "__main__":
    app.run(debug=True)
