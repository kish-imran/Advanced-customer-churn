# ============================================================
# ADVANCED CUSTOMER CHURN PREDICTION
# STREAMLIT APPLICATION
# ============================================================

import os
import joblib
import pandas as pd
import streamlit as st


# ============================================================
# PROJECT PATH
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "model"
)


# ============================================================
# MODEL FILES
# ============================================================

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "best_model.pkl"
)

SCALER_PATH = os.path.join(
    MODEL_DIR,
    "scaler.pkl"
)

FEATURE_PATH = os.path.join(
    MODEL_DIR,
    "feature_names.pkl"
)

INFO_PATH = os.path.join(
    MODEL_DIR,
    "model_info.pkl"
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)


# ============================================================
# TITLE
# ============================================================

st.title(
    "📊 Advanced Customer Churn Prediction System"
)

st.write(
    "Machine Learning system for predicting customer churn."
)


# ============================================================
# CHECK MODEL
# ============================================================

if not os.path.exists(MODEL_PATH):

    st.error(
        "Trained model not found."
    )

    st.warning(
        "First run:\n"
        "python src\\train_model.py"
    )

    st.stop()


# ============================================================
# LOAD MODEL
# ============================================================

model = joblib.load(
    MODEL_PATH
)

scaler = joblib.load(
    SCALER_PATH
)

feature_names = joblib.load(
    FEATURE_PATH
)

model_info = joblib.load(
    INFO_PATH
)


# ============================================================
# MODEL INFORMATION
# ============================================================

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Model",
        model_info["model_name"]
    )

with col2:

    st.metric(
        "Accuracy",
        f"{model_info['accuracy'] * 100:.2f}%"
    )

with col3:

    st.metric(
        "Features",
        model_info["feature_count"]
    )


st.divider()


# ============================================================
# CUSTOMER INFORMATION
# ============================================================

st.header(
    "Customer Information"
)


col1, col2 = st.columns(2)


with col1:

    tenure = st.number_input(
        "Tenure (Months)",
        min_value=0,
        max_value=100,
        value=12
    )

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=70.0
    )

    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=840.0
    )

    contract = st.selectbox(
        "Contract",
        [
            "Month-to-month",
            "One year",
            "Two year"
        ]
    )


with col2:

    internet = st.selectbox(
        "Internet Service",
        [
            "DSL",
            "Fiber optic",
            "No"
        ]
    )

    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    gender = st.selectbox(
        "Gender",
        [
            "Male",
            "Female"
        ]
    )


# ============================================================
# CUSTOMER DATA
# ============================================================

customer_data = {

    "tenure":
        tenure,

    "MonthlyCharges":
        monthly_charges,

    "TotalCharges":
        total_charges,

    "Contract":
        contract,

    "InternetService":
        internet,

    "PaymentMethod":
        payment,

    "gender":
        gender
}


# ============================================================
# PREDICTION
# ============================================================

st.divider()

if st.button(
    "🔮 Predict Customer Churn",
    use_container_width=True
):

    try:

        # DataFrame
        df = pd.DataFrame(
            [customer_data]
        )

        # Encode
        df = pd.get_dummies(
            df,
            drop_first=True
        )

        # Match training columns
        df = df.reindex(
            columns=feature_names,
            fill_value=0
        )

        df = df.astype(float)

        # Scale
        if model_info["model_name"] == "Logistic Regression":

            processed_data = scaler.transform(
                df
            )

        else:

            processed_data = df

        # Prediction
        prediction = model.predict(
            processed_data
        )[0]

        # Probability
        if hasattr(
            model,
            "predict_proba"
        ):

            probability = model.predict_proba(
                processed_data
            )[0][1]

        else:

            probability = float(
                prediction
            )

        # ----------------------------------------------------
        # RESULT
        # ----------------------------------------------------

        st.header(
            "Prediction Result"
        )

        if prediction == 1:

            st.error(
                "⚠️ Customer is likely to CHURN."
            )

        else:

            st.success(
                "✅ Customer is likely to STAY."
            )

        st.metric(
            "Churn Probability",
            f"{probability * 100:.2f}%"
        )

        st.progress(
            float(probability)
        )

        # Risk level
        if probability >= 0.70:

            risk = "HIGH RISK"

        elif probability >= 0.40:

            risk = "MEDIUM RISK"

        else:

            risk = "LOW RISK"

        st.info(
            f"Churn Risk Level: **{risk}**"
        )

    except Exception as error:

        st.error(
            f"Prediction Error: {error}"
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Advanced Customer Churn Prediction | "
    "Machine Learning Project"
)