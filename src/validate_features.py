
"""
PhishGuard - Feature Validation Module

Checks whether extracted URL features
are ready for Machine Learning.
"""

import pandas as pd
import numpy as np

from pathlib import Path


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    BASE_DIR / "data" / "processed"
    / "feature_extracted_urls.csv"
)


def validate_features():

    print("\n========== PHISHGUARD FEATURE VALIDATION ==========\n")

    # Check dataset availability
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {DATASET_PATH}"
        )

    # Load dataset
    df = pd.read_csv(DATASET_PATH)

    print("Dataset loaded successfully!")

    # Dataset dimensions
    print("\n========== DATASET DIMENSIONS ==========")

    print("Total records:", df.shape[0])
    print("Total columns:", df.shape[1])

    # Identify feature columns
    feature_columns = [
        column for column in df.columns
        if column not in ["URL", "label"]
    ]

    print("\nTotal numerical features:", len(feature_columns))

    print("\nFeature names:")

    print(feature_columns)

    # Missing values
    print("\n========== MISSING VALUES ==========")

    print(df.isnull().sum().to_string())

    print(
        "\nTotal missing values:",
        df.isnull().sum().sum()
    )

    # Duplicate URLs
    print("\n========== DUPLICATE CHECK ==========")

    print(
        "Duplicate URLs:",
        df["URL"].duplicated().sum()
    )

    # Label distribution
    print("\n========== LABEL DISTRIBUTION ==========")

    print(df["label"].value_counts().sort_index())

    # Numerical data validation
    print("\n========== NUMERICAL VALIDATION ==========")

    print(
        "Non-numeric feature columns:",
        df[feature_columns].select_dtypes(
            exclude=np.number
        ).columns.tolist()
    )

    # Infinite values
    numeric_df = df[feature_columns].select_dtypes(
        include=np.number
    )

    print(
        "\nInfinite values:",
        np.isinf(numeric_df.to_numpy()).sum()
    )

    # Constant features
    constant_features = [
        column for column in feature_columns
        if df[column].nunique(dropna=False) <= 1
    ]

    print("\nConstant features:", constant_features)

    # Statistical summary
    print("\n========== FEATURE STATISTICS ==========")

    print(numeric_df.describe().round(3).to_string())

    # Sample records
    print("\n========== FIRST 5 RECORDS ==========")

    print(df.head().to_string())

    # Final checks
    print("\n========== VALIDATION SUMMARY ==========")

    print("21 features found:", len(feature_columns) == 21)

    print("Missing values:", df.isnull().sum().sum())

    print("Dataset validation completed!")


if __name__ == "__main__":

    try:
        validate_features()

    except Exception as error:
        print("\nERROR:", error)
