# Advanced Customer Churn Prediction

## About the Project

Advanced Customer Churn Prediction is a Machine Learning project that predicts whether a customer is likely to leave a company.

The system processes customer information and uses multiple classification algorithms to find the best-performing model.

## Machine Learning Models

1. Logistic Regression
2. Random Forest
3. Gradient Boosting

The system automatically compares the models and saves the model with the highest accuracy.

## Features

- Data loading
- Data cleaning
- Missing-value handling
- Categorical data encoding
- Feature scaling
- Train/test splitting
- Multiple ML algorithms
- Model comparison
- Accuracy calculation
- Precision calculation
- Recall calculation
- F1-score calculation
- Classification report
- Confusion matrix
- Customer churn prediction
- Churn probability
- Risk-level prediction
- Streamlit web application

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit

## Project Structure

Advanced-customer-churn/

    dataset/
        customer_churn.csv

    model/
        best_model.pkl
        scaler.pkl
        feature_names.pkl
        model_info.pkl

    src/
        preprocessing.py
        train_model.py
        evaluate_model.py
        predict.py

    app.py
    requirements.txt
    README.md

## Dataset

Place your CSV dataset here:

dataset/customer_churn.csv

The dataset should contain a target column such as:

Churn

The common Telco Customer Churn dataset contains fields such as:

- customerID
- gender
- SeniorCitizen
- Partner
- Dependents
- tenure
- PhoneService
- MultipleLines
- InternetService
- OnlineSecurity
- OnlineBackup
- DeviceProtection
- TechSupport
- StreamingTV
- StreamingMovies
- Contract
- PaperlessBilling
- PaymentMethod
- MonthlyCharges
- TotalCharges
- Churn

## Installation

Open PowerShell inside the project folder.

Install the requirements:

    python -m pip install -r requirements.txt

## Train the Model

Run:

    python src\train_model.py

After successful training, these files will be created:

    model/best_model.pkl
    model/scaler.pkl
    model/feature_names.pkl
    model/model_info.pkl

## Evaluate the Model

Run:

    python src\evaluate_model.py

The program displays:

- Accuracy
- Precision
- Recall
- F1 Score
- Classification Report
- Confusion Matrix

## Run Prediction

Run:

    python src\predict.py

## Run Streamlit Application

Run:

    python -m streamlit run app.py

The application opens a web interface where customer information can be entered and churn can be predicted.

## Prediction Output

The application provides:

- Customer churn prediction
- Churn probability
- Risk level

Risk levels:

- LOW RISK
- MEDIUM RISK
- HIGH RISK

## Machine Learning Workflow

Dataset

↓

Data Preprocessing

↓

Feature Encoding

↓

Train/Test Split

↓

Feature Scaling

↓

Model Training

↓

Model Comparison

↓

Best Model Selection

↓

Model Saving

↓

Prediction

↓

Streamlit Application

## Author

AI / Machine Learning Project

## License

This project is developed for educational and machine learning purposes.