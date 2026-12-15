# Predict with Regression: A Simple Machine Learning Web System

A beginner-friendly Flask application scaffold for entering tabular data features and receiving a prediction from a trained regression or binary classification model. The team has **not yet selected the dataset, target variable, features, or final model**. No training results or model are included.

## Project information

- **Course:** Fundamentals of Artificial Intelligence
- **University:** An-Najah National University
- **Team:**

| Name | University ID |
|---|---|
| Tala Daraghmeh | 12429337 |
| Yazan Nasser | 12400750 |
| Bahaa Alshami | 12428749 |

## Objectives

- Select a real tabular dataset from Kaggle, UCI, or another reliable open source.
- Explore and visualize the data, then handle missing values and encode categorical fields.
- Scale numerical fields when appropriate and prevent data leakage by fitting preprocessing only on training data.
- Split data into 70% training and 30% testing with `random_state=42`.
- Train one suitable model: Linear Regression for numerical prediction or Logistic Regression for binary classification.
- Evaluate with suitable metrics, save the complete preprocessing and model pipeline, and connect it to a Flask interface.

## Requirements

Python 3.9 or newer is recommended. Install packages listed in `requirements.txt`.

## Technologies

Python, Flask, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, and joblib.

## Project structure

```text
ml-prediction-web-system/
├── data/                 # Place the selected dataset here (not committed)
├── notebooks/            # Exploration and visualizations
├── src/                  # Preprocessing and training workflow
├── models/               # Saved pipeline (not committed)
├── templates/            # Flask HTML template
├── static/               # CSS styles
├── slides/               # Presentation materials
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run the web application

```bash
python app.py
```

Open the local address printed by Flask. The app starts without a trained model and explains that setup is pending. The prediction form stays a placeholder until feature names and input handling are selected.

## Prepare and train

1. Agree on a dataset and put a CSV at `data/dataset.csv` (or update `DATA_PATH` in `src/train.py`).
2. Inspect the data and decide the target, feature columns, task type, and any dataset-specific cleaning.
3. Complete the TODOs in `src/train.py`; keep preprocessing inside the scikit-learn pipeline so it learns from the training split only.
4. Run `python -m src.train`. The script uses a 70/30 split with seed 42, prints metrics, and saves the complete pipeline to `models/model.joblib`.
5. Configure matching form fields and prediction handling in the Flask app after the feature set is known.

## Evaluation methods

For regression, the scaffold reports MAE, RMSE, and R². For classification, it reports accuracy and a classification report (precision, recall, and F1). Select and interpret metrics appropriate to the eventual dataset and task. No scores are available yet.

## Remaining project decisions

Dataset source and file, target variable, input features and their types, task type, final estimator, dataset-specific exploration/cleaning, and web form/prediction behavior remain TODOs for the team.