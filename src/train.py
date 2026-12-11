"""Beginner-friendly training workflow template."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             mean_absolute_error, mean_squared_error, r2_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from src.preprocessing import build_preprocessor

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "dataset.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"

def main():
    # TODO: Select dataset path, target, feature columns, task type, and model.
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Add the selected dataset at {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    target = "TODO_TARGET"
    numeric_features = []  # TODO: set after dataset selection
    categorical_features = []  # TODO: set after dataset selection
    task = "TODO"  # choose 'regression' or 'classification'
    X, y = df[numeric_features + categorical_features], df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42
    )
    preprocessor = build_preprocessor(numeric_features, categorical_features)
    if task == "regression":
        estimator = LinearRegression()
    elif task == "classification":
        estimator = LogisticRegression(max_iter=1000)
    else:
        raise ValueError("Set task to regression or classification")
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    if task == "regression":
        print("MAE:", mean_absolute_error(y_test, predictions))
        print("RMSE:", mean_squared_error(y_test, predictions) ** 0.5)
        print("R²:", r2_score(y_test, predictions))
    else:
        print("Accuracy:", accuracy_score(y_test, predictions))
        print(classification_report(y_test, predictions))
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Saved pipeline to {MODEL_PATH}")

if __name__ == "__main__":
    main()
