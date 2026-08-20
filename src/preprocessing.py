# ============================================================
# CUSTOMER CHURN - DATA PREPROCESSING
# ============================================================

import os
import pandas as pd


# ============================================================
# 1. PROJECT PATH
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "customer_churn.csv"
)


# ============================================================
# 2. LOAD AND PREPARE DATA
# ============================================================

def load_and_prepare_data():

    print("=" * 60)
    print("CUSTOMER CHURN - DATA PREPROCESSING")
    print("=" * 60)

    # --------------------------------------------------------
    # Check dataset
    # --------------------------------------------------------

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"\nDataset not found:\n{DATASET_PATH}\n\n"
            "Please put customer_churn.csv inside the dataset folder."
        )

    # --------------------------------------------------------
    # Load CSV
    # --------------------------------------------------------

    df = pd.read_csv(DATASET_PATH)

    print("\nDataset loaded successfully!")
    print(f"Total records: {len(df)}")

    print("\nDataset columns:")
    print(df.columns.tolist())

    # --------------------------------------------------------
    # Target column
    # --------------------------------------------------------

    target_column = "Churn"

    if target_column not in df.columns:
        raise ValueError(
            f"\nTarget column '{target_column}' not found!"
        )

    print(f"\nTarget column: {target_column}")

    # --------------------------------------------------------
    # Remove unnecessary ID column
    # --------------------------------------------------------

    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # --------------------------------------------------------
    # Convert TotalCharges to numeric
    # --------------------------------------------------------

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"],
            errors="coerce"
        )

    # --------------------------------------------------------
    # Remove missing values
    # --------------------------------------------------------

    before = len(df)

    df = df.dropna().reset_index(drop=True)

    removed = before - len(df)

    print(f"\nRemoved missing records: {removed}")

    # --------------------------------------------------------
    # Separate features and target
    # --------------------------------------------------------

    X = df.drop(columns=[target_column])
    y = df[target_column]

    # --------------------------------------------------------
    # Convert categorical features to numbers
    # --------------------------------------------------------

    X = pd.get_dummies(
        X,
        drop_first=True,
        dtype=int
    )

    # --------------------------------------------------------
    # Convert target to 0 and 1
    # No = 0
    # Yes = 1
    # --------------------------------------------------------

    y = y.map({
        "No": 0,
        "Yes": 1
    })

    # --------------------------------------------------------
    # Safety check
    # --------------------------------------------------------

    if len(X) == 0:
        raise ValueError(
            "\nERROR: Preprocessing produced 0 samples."
        )

    if y.isna().any():
        raise ValueError(
            "\nERROR: Target column contains invalid values."
        )

    # --------------------------------------------------------
    # Final information
    # --------------------------------------------------------

    print("\nPreprocessing completed!")
    print(f"Number of samples: {len(X)}")
    print(f"Number of features: {X.shape[1]}")

    print("\nTarget distribution:")
    print(y.value_counts())

    return X, y, target_column


# ============================================================
# END OF FILE
# ============================================================