
"""
PhishGuard - Dataset Leakage and Quality Audit

Checks:
1. Dataset structure
2. Label distribution
3. Missing values
4. Duplicate records
5. Cross-split duplicate records
6. Potential identifier leakage
7. Constant features
"""

import pandas as pd
import numpy as np

from pathlib import Path


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

SPLIT_DIR = BASE_DIR / "data" / "processed" / "splits"

FILES = {
    "Training": SPLIT_DIR / "train.csv",
    "Validation": SPLIT_DIR / "validation.csv",
    "Testing": SPLIT_DIR / "test.csv"
}


# ==========================================
# 2. LOAD DATASETS
# ==========================================

def load_datasets():

    datasets = {}

    for name, path in FILES.items():

        if not path.exists():
            raise FileNotFoundError(path)

        datasets[name] = pd.read_csv(path)

    return datasets


# ==========================================
# 3. DATASET INFORMATION
# ==========================================

def inspect_datasets(datasets):

    print("\n========== DATASET STRUCTURE ==========\n")

    for name, df in datasets.items():

        print(f"\n{name} DATASET")

        print("Rows:", len(df))

        print("Columns:", len(df.columns))

        print("Column names:")

        print(df.columns.tolist())

        print("Missing values:", df.isnull().sum().sum())

        print("Duplicate complete rows:", df.duplicated().sum())

        if "label" not in df.columns:
            raise ValueError(
                f"'label' column missing in {name}"
            )

        print("\nLabel distribution:")

        print(df["label"].value_counts().sort_index())

        print("\nLabel percentages:")

        print(
            (df["label"].value_counts(normalize=True) * 100)
            .round(2)
        )


# ==========================================
# 4. FEATURE CONSISTENCY
# ==========================================

def check_features(datasets):

    print("\n========== FEATURE CONSISTENCY ==========\n")

    feature_sets = {}

    for name, df in datasets.items():

        feature_sets[name] = set(
            df.columns.drop("label")
        )

    reference = feature_sets["Training"]

    for name, columns in feature_sets.items():

        if columns != reference:

            print(f"WARNING: {name} features differ.")

            print("Missing:", reference - columns)

            print("Extra:", columns - reference)

        else:

            print(f"{name}: Feature columns match.")

    print("\nNumber of model features:", len(reference))


# ==========================================
# 5. CROSS-SPLIT DUPLICATE CHECK
# ==========================================

def check_cross_split_duplicates(datasets):

    print("\n========== CROSS-SPLIT DUPLICATE AUDIT ==========\n")

    feature_columns = [
        c for c in datasets["Training"].columns
        if c != "label"
    ]

    # Exact duplicate feature vectors
    feature_frames = {}

    for name, df in datasets.items():

        feature_frames[name] = df[feature_columns].copy()

    split_names = list(feature_frames.keys())

    for i in range(len(split_names)):

        for j in range(i + 1, len(split_names)):

            first = split_names[i]

            second = split_names[j]

            first_rows = feature_frames[first].drop_duplicates()

            second_rows = feature_frames[second].drop_duplicates()

            overlap = pd.merge(
                first_rows,
                second_rows,
                on=feature_columns,
                how="inner"
            )

            print(
                f"{first} vs {second}: "
                f"{len(overlap)} shared unique feature vectors"
            )

    print(
        "\nNote: Identical feature vectors require investigation; "
        "they do not automatically prove data leakage."
    )


# ==========================================
# 6. IDENTIFIER OVERLAP CHECK
# ==========================================

def check_identifiers(datasets):

    print("\n========== IDENTIFIER AUDIT ==========\n")

    for name, df in datasets.items():

        candidates = [
            col for col in df.columns
            if any(
                word in col.lower()
                for word in ["url", "filename", "domain"]
            )
        ]

        print(f"{name} identifier-like columns:", candidates)

    print(
        "\nReview identifier columns to ensure raw URL identities "
        "are not being used as model features."
    )


# ==========================================
# 7. CONSTANT FEATURE CHECK
# ==========================================

def check_constant_features(datasets):

    print("\n========== CONSTANT FEATURE AUDIT ==========\n")

    df = datasets["Training"]

    feature_columns = [
        c for c in df.columns
        if c != "label"
    ]

    constant_columns = [
        col for col in feature_columns
        if df[col].nunique(dropna=False) <= 1
    ]

    if constant_columns:

        print("Constant features:", constant_columns)

    else:

        print("No constant features detected.")


# ==========================================
# 8. MAIN EXECUTION
# ==========================================

def main():

    print("\n========== PHISHGUARD DATASET AUDIT ==========\n")

    datasets = load_datasets()

    inspect_datasets(datasets)

    check_features(datasets)

    check_cross_split_duplicates(datasets)

    check_identifiers(datasets)

    check_constant_features(datasets)

    print("\n========== DATASET AUDIT COMPLETED ==========\n")


if __name__ == "__main__":

    main()
