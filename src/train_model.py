# ============================================================
# ADVANCED CUSTOMER CHURN
# MODEL TRAINING
# ============================================================

import os
import joblib

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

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
# PROJECT PATHS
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

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)


# ============================================================
# LOAD DATA
# ============================================================

X, y, target_column = load_and_prepare_data()


# ============================================================
# SAVE FEATURE NAMES
# ============================================================

feature_names = list(
    X.columns
)

joblib.dump(
    feature_names,
    os.path.join(
        MODEL_DIR,
        "feature_names.pkl"
    )
)


# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y
)


print("\n" + "=" * 60)
print("TRAIN TEST SPLIT")
print("=" * 60)

print(
    "Training samples:",
    len(X_train)
)

print(
    "Testing samples:",
    len(X_test)
)


# ============================================================
# SCALING
# ============================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(
    X_train
)

X_test_scaled = scaler.transform(
    X_test
)


# Save scaler
joblib.dump(
    scaler,
    os.path.join(
        MODEL_DIR,
        "scaler.pkl"
    )
)


# ============================================================
# MACHINE LEARNING MODELS
# ============================================================

models = {

    "Logistic Regression":
        LogisticRegression(
            max_iter=2000,
            random_state=42
        ),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced"
        ),

    "Gradient Boosting":
        GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        )
}


# ============================================================
# TRAIN MODELS
# ============================================================

results = {}

best_model = None
best_model_name = None
best_accuracy = 0


print("\n" + "=" * 60)
print("MODEL TRAINING")
print("=" * 60)


for name, model in models.items():

    print("\nTraining:", name)

    # Logistic Regression uses scaled data
    if name == "Logistic Regression":

        model.fit(
            X_train_scaled,
            y_train
        )

        predictions = model.predict(
            X_test_scaled
        )

    else:

        model.fit(
            X_train,
            y_train
        )

        predictions = model.predict(
            X_test
        )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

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

    results[name] = {

        "accuracy": accuracy,

        "precision": precision,

        "recall": recall,

        "f1": f1
    }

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

    # --------------------------------------------------------
    # Select best model
    # --------------------------------------------------------

    if accuracy > best_accuracy:

        best_accuracy = accuracy

        best_model = model

        best_model_name = name


# ============================================================
# BEST MODEL
# ============================================================

print("\n" + "=" * 60)
print("BEST MODEL")
print("=" * 60)

print(
    "Model:",
    best_model_name
)

print(
    "Accuracy:",
    f"{best_accuracy * 100:.2f}%"
)


# ============================================================
# FINAL PREDICTION
# ============================================================

if best_model_name == "Logistic Regression":

    final_predictions = best_model.predict(
        X_test_scaled
    )

else:

    final_predictions = best_model.predict(
        X_test
    )


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        final_predictions,
        zero_division=0
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        final_predictions
    )
)


# ============================================================
# SAVE BEST MODEL
# ============================================================

joblib.dump(
    best_model,
    os.path.join(
        MODEL_DIR,
        "best_model.pkl"
    )
)


# ============================================================
# SAVE MODEL INFORMATION
# ============================================================

model_info = {

    "model_name":
        best_model_name,

    "accuracy":
        float(best_accuracy),

    "target_column":
        target_column,

    "feature_count":
        len(feature_names),

    "results":
        results
}


joblib.dump(
    model_info,
    os.path.join(
        MODEL_DIR,
        "model_info.pkl"
    )
)


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 60)
print("TRAINING COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nSaved files:")

print(
    "1. model/best_model.pkl"
)

print(
    "2. model/scaler.pkl"
)

print(
    "3. model/feature_names.pkl"
)

print(
    "4. model/model_info.pkl"
)