# ============================================================
# ADVANCED CUSTOMER CHURN
# CUSTOMER PREDICTION
# ============================================================

import os
import joblib
import pandas as pd


# ============================================================
# PROJECT PATH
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
# LOAD MODEL FILES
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
# PREDICTION FUNCTION
# ============================================================

def predict_customer(customer_data):

    # Convert dictionary to DataFrame
    df = pd.DataFrame(
        [customer_data]
    )

    # Remove ID if provided
    for column in [
        "customerID",
        "Customer ID",
        "CustomerID",
        "User ID"
    ]:

        if column in df.columns:

            df.drop(
                column,
                axis=1,
                inplace=True
            )

    # TotalCharges conversion
    if "TotalCharges" in df.columns:

        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"],
            errors="coerce"
        )

    # Encode categorical data
    df = pd.get_dummies(
        df,
        drop_first=True
    )

    # Match training features
    df = df.reindex(
        columns=feature_names,
        fill_value=0
    )

    df = df.astype(float)

    # Scale if Logistic Regression
    if model_info["model_name"] == "Logistic Regression":

        df_processed = scaler.transform(
            df
        )

    else:

        df_processed = df

    # Prediction
    prediction = model.predict(
        df_processed
    )[0]

    # Probability
    if hasattr(
        model,
        "predict_proba"
    ):

        probability = model.predict_proba(
            df_processed
        )[0][1]

    else:

        probability = float(
            prediction
        )

    return prediction, probability


# ============================================================
# COMMAND LINE APP
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("CUSTOMER CHURN PREDICTION")
    print("=" * 60)

    customer = {}

    print("\nEnter customer information.")
    print("Type 'done' when finished.")

    while True:

        feature = input(
            "\nFeature name: "
        )

        if feature.lower() == "done":
            break

        value = input(
            "Value: "
        )

        customer[feature] = value

    try:

        prediction, probability = predict_customer(
            customer
        )

        print("\n" + "=" * 60)

        if prediction == 1:

            print(
                "RESULT: CUSTOMER MAY CHURN"
            )

        else:

            print(
                "RESULT: CUSTOMER MAY STAY"
            )

        print(
            f"Churn Probability: "
            f"{probability * 100:.2f}%"
        )

        print("=" * 60)

    except Exception as error:

        print("\nPrediction Error:")
        print(error)