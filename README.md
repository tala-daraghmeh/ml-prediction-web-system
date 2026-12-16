# Predict with Regression: A Heart Disease Prediction Web System

A machine learning web application that uses Logistic Regression to predict heart disease target classes based on user-provided health-related features. The system includes data preprocessing, model training, evaluation, and a Flask web interface for generating predictions.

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

- Work with a real-world tabular Heart Disease dataset.
- Explore and inspect the dataset before model training.
- Remove duplicate records to reduce the risk of identical records appearing in both training and testing sets.
- Handle numerical and categorical features using appropriate preprocessing techniques.
- Scale numerical features and encode categorical features.
- Split the dataset into 70% training and 30% testing with `random_state=42`.
- Train a Logistic Regression classification model.
- Evaluate the model using accuracy, precision, recall, F1-score, and a confusion matrix.
- Save the complete preprocessing and model pipeline.
- Integrate the trained model into a Flask web application that accepts user inputs and displays prediction results.

## Dataset

- **Dataset:** Heart Disease dataset.
- **Source:** Kaggle.
- **File:** `data/dataset.csv`
- **Original shape:** 1025 rows and 14 columns.
- **Shape after removing duplicates:** 302 rows and 14 columns.
- **Target variable:** `target`
- **Input features:** 13 features.

The dataset contains the following features:

`age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, and `thal`.

The target variable is used for binary classification.

## Technologies

Python, Flask, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, and joblib.

## Project structure

```text
ml-prediction-web-system/
├── data/
│   └── dataset.csv
├── models/
│   └── model.joblib
├── notebooks/
│   └── 01_data_exploration.ipynb
├── src/
│   ├── inspect_data.py
│   ├── preprocessing.py
│   └── train.py
├── static/
│   └── style.css
├── templates/
│   └── index.html
├── slides/
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Python 3.10 or newer is recommended.

1. Clone the repository:

```bash
git clone https://github.com/tala-daraghmeh/ml-prediction-web-system.git
cd ml-prediction-web-system
```

2. Install the required packages:

```bash
pip install -r requirements.txt
```

## Run the web application

Make sure the trained model exists at `models/model.joblib`.

Run:

```bash
python app.py
```

Open the local address:

```text
http://127.0.0.1:5000
```

Enter the required 13 feature values and submit the form to receive a prediction from the trained model.

## Data preprocessing and model training

The preprocessing workflow is implemented in `src/preprocessing.py`.

- Numerical features are handled using median imputation and StandardScaler.
- Categorical features are handled using most-frequent imputation and OneHotEncoder.
- A ColumnTransformer applies the appropriate preprocessing to each feature group.
- Preprocessing and Logistic Regression are combined into a single scikit-learn Pipeline.

To inspect the dataset, run:

```bash
python src/inspect_data.py
```

To train and evaluate the model, run:

```bash
python -m src.train
```

The training script removes duplicate records, separates the features from the target, and splits the data into training and testing sets using a 70/30 ratio.

The trained preprocessing and model pipeline is saved to:

```text
models/model.joblib
```

## Model evaluation

The Logistic Regression model was evaluated on the test set using the following metrics:

| Metric | Result |
|---|---:|
| Accuracy | 85.71% |
| Precision (Class 0) | 0.84 |
| Recall (Class 0) | 0.86 |
| F1-score (Class 0) | 0.85 |
| Precision (Class 1) | 0.88 |
| Recall (Class 1) | 0.86 |
| F1-score (Class 1) | 0.87 |

**Confusion Matrix:**

```text
[[36  6]
 [ 7 42]]
```

The test set contained 91 records, and the model correctly classified 78 of them.

## Web application

The Flask application provides a web interface for entering the 13 input features.

The application:
1. Receives the user's input through an HTML form.
2. Converts the input into a pandas DataFrame.
3. Loads the saved preprocessing and model pipeline.
4. Generates a prediction using Logistic Regression.
5. Displays the predicted target class on the webpage.

This project is developed for educational purposes as part of the Fundamentals of Artificial Intelligence course.
