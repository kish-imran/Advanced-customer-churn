# ============================================================
# ADVANCED CUSTOMER CHURN
# MODEL EVALUATION
# ============================================================

import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from preprocessing import load_and_prepare_data


# ============================================================
# PATH
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "model"
)


# ============================================================
# CHECK MODEL FILES
# ============================================================

required_files = [
    "best_model.pkl",
    "scaler.pkl",
    "feature_names.pkl",
    "model_info.pkl"
]

for filename in required_files:

    path = os.path.join(
        MODEL_DIR,
        filename
    )

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"Missing model file: {path}\n"
            "Run train_model.py first."
        )


# ============================================================
# LOAD MODEL
# ============================================================

model = joblib.load(
    os.path.join(
        MODEL_DIR,
        "best_model.pkl"
    )
)

scaler = joblib.load(
    os.path.join(
        MODEL_DIR,
        "scaler.pkl"
    )
)

feature_names = joblib.load(
    os.path.join(
        MODEL_DIR,
        "feature_names.pkl"
    )
)

model_info = joblib.load(
    os.path.join(
        MODEL_DIR,
        "model_info.pkl"
    )
)


# ============================================================
# LOAD DATA
# ============================================================

X, y, target_column = load_and_prepare_data()


# ============================================================
# MATCH FEATURES
# ============================================================

X = X.reindex(
    columns=feature_names,
    fill_value=0
)


# ============================================================
# SPLIT DATA
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y
)


# ============================================================
# PREPARE TEST DATA
# ============================================================

if model_info["model_name"] == "Logistic Regression":

    X_test_processed = scaler.transform(
        X_test
    )

else:

    X_test_processed = X_test


# ============================================================
# PREDICTION
# ============================================================

predictions = model.predict(
    X_test_processed
)


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    predictions
)

precision = precision_score(
    y_test,
    predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    predictions,
    zero_division=0
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("=" * 60)
print("ADVANCED CUSTOMER CHURN - MODEL EVALUATION")
print("=" * 60)

print(
    "\nModel:",
    model_info["model_name"]
)

print(
    f"Accuracy : {accuracy * 100:.2f}%"
)

print(
    f"Precision: {precision * 100:.2f}%"
)

print(
    f"Recall   : {recall * 100:.2f}%"
)

print(
    f"F1 Score : {f1 * 100:.2f}%"
)


# ============================================================
# REPORT
# ============================================================

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

print(
    confusion_matrix(
        y_test,
        predictions
    )
)