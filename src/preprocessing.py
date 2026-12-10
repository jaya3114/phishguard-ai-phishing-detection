
"""
PhishGuard - Dataset Cleaning Module

Tasks:
1. Load original dataset.
2. Select URL and label columns.
3. Remove missing URLs and labels.
4. Validate labels.
5. Remove conflicting URL labels.
6. Remove duplicate URLs.
7. Save cleaned dataset.
"""

import pandas as pd
from pathlib import Path


# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Input and output paths
DATASET_PATH = (
    BASE_DIR / "data" / "raw"
    / "PhiUSIIL_Phishing_URL_Dataset.csv"
)

OUTPUT_PATH = (
    BASE_DIR / "data" / "processed"
    / "cleaned_urls.csv"
)


def load_dataset():
    """Load original dataset."""

    print("\n========== LOADING DATASET ==========\n")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(
        DATASET_PATH,
        encoding="utf-8-sig",
        low_memory=False
    )

    print("Dataset loaded successfully!")
    print("Original records:", len(df))

    return df


def clean_dataset(df):
    """Clean URL and label data."""

    print("\n========== DATA CLEANING STARTED ==========\n")

    original_count = len(df)

    # Check required columns
    required_columns = ["URL", "label"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Required column '{column}' not found."
            )

    # Keep only required columns
    df = df[["URL", "label"]].copy()

    # Remove missing values
    df = df.dropna(subset=["URL", "label"]).copy()

    after_missing = len(df)

    # Convert URLs to strings and remove outer spaces
    df["URL"] = df["URL"].astype(str).str.strip()

    # Convert labels to numeric values
    df["label"] = pd.to_numeric(
        df["label"],
        errors="coerce"
    )

    # Remove invalid or missing labels
    df = df.dropna(subset=["label"]).copy()

    # Keep only legitimate (1) and phishing (0)
    df = df[df["label"].isin([0, 1])].copy()

    after_labels = len(df)

    # Remove empty URLs
    df = df[df["URL"] != ""].copy()

    # Convert labels to integers
    df["label"] = df["label"].astype(int)

    # Find URLs that have conflicting labels
    label_counts = df.groupby("URL")["label"].nunique()

    conflicting_urls = label_counts[
        label_counts > 1
    ].index

    # Remove all records with conflicting labels
    df = df[
        ~df["URL"].isin(conflicting_urls)
    ].copy()

    conflicting_count = len(conflicting_urls)

    # Remove duplicate URLs with the same label
    before_duplicates = len(df)

    df = df.drop_duplicates(
        subset=["URL"],
        keep="first"
    ).copy()

    duplicate_count = before_duplicates - len(df)

    # Reset row index
    df = df.reset_index(drop=True)

    # Save cleaned dataset
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8"
    )

    # Cleaning report
    print("========== CLEANING REPORT ==========\n")

    print("Original records:", original_count)

    print(
        "Records after missing-value removal:",
        after_missing
    )

    print(
        "Records after label validation:",
        after_labels
    )

    print(
        "Conflicting URLs removed:",
        conflicting_count
    )

    print(
        "Duplicate URLs removed:",
        duplicate_count
    )

    print("\nFinal cleaned records:", len(df))

    print("\n========== LABEL DISTRIBUTION ==========\n")

    print(df["label"].value_counts().sort_index())

    print("\n========== DATASET SAVED ==========\n")

    print("Saved location:", OUTPUT_PATH)

    return df


def main():

    try:
        dataset = load_dataset()

        cleaned_data = clean_dataset(dataset)

        print("\nCleaning completed successfully!")

    except Exception as error:
        print("\nERROR:", error)


if __name__ == "__main__":
    main()
