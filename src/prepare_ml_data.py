
"""
PhishGuard - Machine Learning Data Preparation

1. Load extracted features.
2. Validate numerical data.
3. Separate X and y.
4. Split data into training, validation and testing.
5. Save prepared datasets.
"""

import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.model_selection import train_test_split


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR / "data" / "processed"
    / "feature_extracted_urls.csv"
)

OUTPUT_DIR = (
    BASE_DIR / "data" / "processed" / "splits"
)


# ==========================================
# DATA PREPARATION
# ==========================================

def prepare_data():

    print("\n========== PHISHGUARD ML DATA PREPARATION ==========\n")

    # Load dataset
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    print("Dataset loaded successfully!")
    print("Total records:", len(df))

    # Check required columns
    if not {"URL", "label"}.issubset(df.columns):
        raise ValueError("URL or label column missing.")

    # Identify numerical feature columns
    feature_columns = [
        column for column in df.columns
        if column not in ["URL", "label"]
    ]

    if len(feature_columns) != 21:
        raise ValueError(
            f"Expected 21 features, found {len(feature_columns)}."
        )

    # Check numerical data types
    X = df[feature_columns].copy()

    if not all(
        pd.api.types.is_numeric_dtype(X[col])
        for col in X.columns
    ):
        raise ValueError("Non-numerical feature detected.")

    # Check missing values
    if X.isnull().sum().sum() > 0:
        raise ValueError("Missing feature values detected.")

    # Check infinite values
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Infinite feature values detected.")

    # Check duplicate URLs
    duplicate_count = df["URL"].duplicated().sum()

    print("Duplicate URLs:", duplicate_count)

    if duplicate_count > 0:
        raise ValueError(
            "Duplicate URLs detected. Clean the dataset first."
        )

    # Separate target variable
    y = pd.to_numeric(df["label"], errors="coerce")

    if y.isnull().any() or not y.isin([0, 1]).all():
        raise ValueError("Invalid target labels detected.")

    y = y.astype(int)

    if y.nunique() != 2:
        raise ValueError("Both target classes are required.")

    print("\nFeature count:", len(feature_columns))

    print("\nLabel distribution:")
    print(y.value_counts().sort_index())

    # Split 70% training and 30% temporary data
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y
    )

    # Split remaining 30% equally
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    # Create output directory
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save datasets with labels
    train_data = X_train.copy()
    train_data["label"] = y_train

    val_data = X_val.copy()
    val_data["label"] = y_val

    test_data = X_test.copy()
    test_data["label"] = y_test

    train_data.to_csv(
        OUTPUT_DIR / "train.csv",
        index=False
    )

    val_data.to_csv(
        OUTPUT_DIR / "validation.csv",
        index=False
    )

    test_data.to_csv(
        OUTPUT_DIR / "test.csv",
        index=False
    )

    # Display report
    print("\n========== DATA SPLIT REPORT ==========\n")

    print("Training records:", len(train_data))
    print("Validation records:", len(val_data))
    print("Testing records:", len(test_data))

    print(
        "\nTraining percentage:",
        round(len(train_data) / len(df) * 100, 2), "%"
    )

    print(
        "Validation percentage:",
        round(len(val_data) / len(df) * 100, 2), "%"
    )

    print(
        "Testing percentage:",
        round(len(test_data) / len(df) * 100, 2), "%"
    )

    print("\n========== FILES SAVED ==========\n")

    print("train.csv")
    print("validation.csv")
    print("test.csv")

    print("\nSaved folder:", OUTPUT_DIR)

    print("\nML data preparation completed successfully!")


if __name__ == "__main__":

    try:
        prepare_data()

    except Exception as error:
        print("\nERROR:", error)
