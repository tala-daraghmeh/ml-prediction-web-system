
"""Training workflow for the Heart Disease classification project."""

from pathlib import Path
import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "dataset.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"


def main():

    # check if the dataset exists
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    # load dataset
    df = pd.read_csv(DATA_PATH)

    # remove duplicate records
    df = df.drop_duplicates()

    print("Dataset shape after removing duplicates:", df.shape)

    # separate features and target
    target = "target"
    X = df.drop(columns=[target])
    y = df[target]

    # split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y
    )

    # build preprocessing pipeline
    preprocessor = build_preprocessor()

    # create Logistic Regression model
    estimator = LogisticRegression(max_iter=1000)

    # combine preprocessing and model into one pipeline
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", estimator)
    ])

    # train the model
    pipeline.fit(X_train, y_train)

    # make predictions
    predictions = pipeline.predict(X_test)

    # evaluate the model
    print("\nModel Evaluation")
    print("----------------")

    print("Accuracy:", accuracy_score(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    # save the trained pipeline
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    print(f"\nModel saved successfully to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
